"""Model construction, optimization, validation, and checkpointing for GCAFS.

The trainer wraps the GraphCast predictor with training-only normalization,
optimizes the joint GCAFS objective, and stores enough metadata to reject
checkpoints created with incompatible data or model configuration.
"""
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import pickle

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import optax

from graphcast import autoregressive, gcafs, gcafs_losses, graphcast, normalization
from graphcast import xarray_jax, xarray_tree


# The transition width is a small fraction of the log-space target standard
# deviation. It keeps the zero-boundary projection smooth for gradients.
LOG_SPACE_SOFTNESS = 0.01


def wrapped_predictor(model_config, task, statistics):
  """Build a normalized GraphCast predictor for GCAFS targets.

  Args:
    model_config: GraphCast model architecture configuration.
    task: GCAFS task configuration, including explicit aerosol dimensions.
    statistics: Tuple of training-derived transformed means and standard
      deviations, log-space residual scales, physical aerosol mass scales,
      log1p reference scales, and physical-space target error scales.

  Returns:
    Autoregressive GraphCast predictor with input normalization and residual
    scaling configured from ``statistics``.
  """
  means, stds, diffs, _, log_scales, _ = statistics
  predictor = graphcast.GraphCast(model_config, task)
  predictor = normalization.InputsAndResiduals(
      predictor, stddev_by_level=stds, mean_by_level=means,
      diffs_stddev_by_level=diffs)
  # Encode aerosol history before residual normalization and decode each
  # constrained one-step output before autoregressive feedback.
  predictor = Log1pConcentrations(predictor, log_scales, stds)
  return autoregressive.Predictor(predictor, gradient_checkpointing=True)


class Log1pConcentrations:
  """Transform aerosol and AOD fields between physical and model spaces.

  Inputs are represented as ``log1p(value / reference_scale)`` before the
  existing residual normalizer. Predictions are smoothly constrained to the
  valid nonnegative log domain and converted back to physical units before
  they reach the loss or the next autoregressive step.
  """

  def __init__(self, predictor, reference_scales, log_field_scales,
               softness=LOG_SPACE_SOFTNESS):
    """Initialize the log1p transform wrapper.

    Args:
      predictor: One-step predictor that consumes and returns log-space
        aerosol and AOD fields.
      reference_scales: Per-variable physical reference scales, optionally
        retaining a hybrid-level coordinate.
      log_field_scales: Per-variable standard deviations in transformed space,
        used to scale the smooth zero-boundary transition.
      softness: Transition width as a fraction of transformed-space standard
        deviation. Defaults to ``LOG_SPACE_SOFTNESS``.

    Raises:
      ValueError: If ``softness`` is not positive.
    """
    if softness <= 0:
      raise ValueError("Log-space positivity softness must be positive")
    self._predictor = predictor
    self._reference_scales = reference_scales
    self._log_field_scales = log_field_scales
    self._softness = softness

  def __call__(self, inputs, targets_template, forcings, **kwargs):
    """Predict one frame in log space and return physical aerosol and AOD.

    Args:
      inputs: Historical predictor inputs in physical units.
      targets_template: Target names and coordinates for the next frame.
      forcings: Known future forcing variables.
      **kwargs: Additional options forwarded to the wrapped predictor.

    Returns:
      Prediction dataset in physical units. Aerosol concentrations and total
      AOD are nonnegative; other predictions are unchanged.

    Raises:
      KeyError: If a transformed input or output has no reference or
        normalization scale.
    """
    log_inputs = xarray_tree.map_structure(self._encode, inputs)
    log_predictions = self._predictor(
        log_inputs, targets_template, forcings, **kwargs)
    return xarray_tree.map_structure(self._decode, log_predictions)

  def _encode(self, variable):
    """Map one physical aerosol or AOD field to its log1p representation."""
    if variable.name not in gcafs.LOG_TRANSFORM_VARIABLES:
      return variable
    if variable.name not in self._reference_scales:
      raise KeyError(f"Missing log reference scale for {variable.name}")
    reference = self._reference_scales[variable.name].broadcast_like(variable)
    values = xarray_jax.unwrap_data(variable)
    reference_values = xarray_jax.unwrap_data(reference)
    transformed = jnp.log1p(values / reference_values)
    return xarray_jax.DataArray(
        transformed, coords=variable.coords, dims=variable.dims,
        name=variable.name, attrs=variable.attrs)

  def _decode(self, variable):
    """Constrain one log-space output and convert it to physical units."""
    if variable.name not in gcafs.LOG_TRANSFORM_VARIABLES:
      return variable
    if variable.name not in self._reference_scales:
      raise KeyError(f"Missing log reference scale for {variable.name}")
    if variable.name not in self._log_field_scales:
      raise KeyError(f"Missing log normalization scale for {variable.name}")
    reference = self._reference_scales[variable.name].broadcast_like(variable)
    log_scale = self._log_field_scales[variable.name].broadcast_like(variable)
    values = xarray_jax.unwrap_data(variable)
    reference_values = xarray_jax.unwrap_data(reference)
    log_scale_values = xarray_jax.unwrap_data(log_scale)
    transition = self._softness * log_scale_values
    nonnegative_log = transition * jax.nn.softplus(values / transition)
    physical = reference_values * jnp.expm1(nonnegative_log)
    return xarray_jax.DataArray(
        physical, coords=variable.coords, dims=variable.dims,
        name=variable.name, attrs=variable.attrs)


def build_model(model_config, task, statistics, loss_config, units):
  """Create the Haiku model that returns loss and diagnostics.

  Args:
    model_config: GraphCast model architecture configuration.
    task: GCAFS task configuration.
    statistics: Training normalization, physical loss scales, and mass scales.
    loss_config: Settings for field, mass, and optional spatial losses.
    units: Variable-to-units mapping used to interpret aerosol predictions.

  Returns:
    Haiku transformed-with-state object exposing ``init`` and ``apply``. Its
    forward call predicts all targets, evaluates the joint loss, and adds
    forecast metrics.
  """
  means, stds, diffs, mass_scales, _, physical_diffs = statistics

  @hk.transform_with_state
  def forward(inputs, targets, forcings, geometry):
    """Predict one rollout and evaluate its objective inside the Haiku model."""
    predictor = wrapped_predictor(model_config, task, statistics)
    predictions = predictor(inputs, targets, forcings)
    log_variances = hk.get_parameter('task_log_variances', (3,), init=jnp.zeros)
    loss, diagnostics = gcafs_losses.objective(
        predictions, targets, geometry, physical_diffs, mass_scales,
        log_variances, loss_config, aerosol_units=units)
    diagnostics.update(gcafs_losses.forecast_metrics(predictions, targets, inputs))
    return loss, diagnostics
  return forward


def checkpoint_metadata(model_config, task, statistics, loss_config, dataset, optimizer_config):
  """Build a JSON-compatible record of checkpoint compatibility inputs.

  Args:
    model_config: GraphCast architecture configuration.
    task: Task schema used to construct model inputs and outputs.
    statistics: Training-derived normalization and mass scales.
    loss_config: Loss configuration used during optimization.
    dataset: Prepared data supplying provenance, units, and coordinate values.
    optimizer_config: Mapping of optimizer hyperparameters.

  Returns:
    Dictionary that can be serialized as JSON and compared exactly when a
    checkpoint is restored.
  """
  digest = hashlib.sha256()
  for stats in statistics:
    for name in sorted(stats):
      digest.update(name.encode())
      digest.update(np.asarray(stats[name]).tobytes())
  return json.loads(json.dumps({
      'format_version': 1, 'model': dataclasses.asdict(model_config),
      'task': dataclasses.asdict(task), 'loss': dataclasses.asdict(loss_config),
      'output_constraint': {
          'variables': sorted((*gcafs.AEROSOLS, gcafs.AOD)),
          'transform': 'log1p(value / training_reference_scale)',
          'softness': LOG_SPACE_SOFTNESS,
      },
      'statistics_sha256': digest.hexdigest(), 'optimizer': optimizer_config,
      'ancillary_version': dataset.attrs['ancillary_version'],
      'ancillary_provenance': dataset.attrs['ancillary_provenance'],
      'source': dataset.attrs['source'],
      'units': {n: dataset[n].attrs['units'] for n in task.input_variables},
      'coordinates': {d: dataset[d].values.tolist() for d in ('lat', 'lon', 'hybrid', 'level', 'soil_layer', 'land_class')},
  }))


class Trainer:
  """Own model parameters, optimizer state, training steps, and checkpoints."""
  def __init__(self, model_config, task, statistics, loss_config, metadata,
               example_batch, learning_rate=1e-4, weight_decay=1e-4, seed=0):
    """Initialize model and optimizer state from an example training batch.

    Args:
      model_config: GraphCast architecture configuration.
      task: GCAFS task schema.
      statistics: Training-derived normalization and mass scales.
      loss_config: Objective settings.
      metadata: Compatibility metadata stored with future checkpoints.
      example_batch: ``(inputs, targets, forcings, geometry)`` batch used to
        initialize model parameters and state.
      learning_rate: AdamW learning rate. Defaults to 1e-4.
      weight_decay: AdamW decoupled weight decay. Defaults to 1e-4.
      seed: Random seed for parameter initialization and model calls. Defaults
        to 0.
    """
    self.model = build_model(model_config, task, statistics, loss_config, metadata['units'])
    @hk.transform_with_state
    def predict(inputs, targets_template, forcings):
      """Run the wrapped predictor for the inference-only transformed model."""
      return wrapped_predictor(model_config, task, statistics)(inputs, targets_template, forcings)
    self._predict = jax.jit(predict.apply)
    self.statistics = statistics
    self.metadata = metadata
    self.optimizer = optax.adamw(learning_rate, weight_decay=weight_decay)
    self.key = jax.random.PRNGKey(seed)
    self.params, self.state = self.model.init(self.key, *example_batch)
    self.opt_state = self.optimizer.init(self.params)
    self.step = 0
    def evaluate(params, state, key, *batch):
      """Evaluate the forward loss without applying an optimizer update."""
      (loss, diag), next_state = self.model.apply(params, state, key, *batch)
      return loss, (diag, next_state)
    self._grads = jax.jit(jax.value_and_grad(evaluate, has_aux=True))
    self._evaluate = jax.jit(evaluate)
    self._update = jax.jit(lambda grads, state, params: self.optimizer.update(grads, state, params))

  def train_step(self, batch, comm=None):
    """Apply one optimizer update and return host-readable diagnostics.

    Args:
      batch: ``(inputs, targets, forcings, geometry)`` training batch.
      comm: Optional MPI-like communicator. When provided, gradients and
        reported diagnostics are averaged across ranks. Defaults to None.

    Returns:
      Dictionary mapping diagnostic names to Python floats.

    Raises:
      FloatingPointError: If the loss or any gradient is nonfinite; in that
        case the optimizer update is skipped.
    """
    self.key, key = jax.random.split(self.key)
    (loss, (diag, state)), grads = self._grads(self.params, self.state, key, *batch)
    if comm is not None:
      # Average gradients on the host so the learned uncertainty parameters
      # are synchronized too; MPI collectives stay outside compiled JAX code.
      def average(x):
        """Average one JAX tree leaf across the participating MPI ranks."""
        source = np.asarray(x)
        result = np.empty_like(source)
        comm.Allreduce(source, result)
        return jnp.asarray(result / comm.Get_size())
      grads = jax.tree_util.tree_map(average, grads)
      loss, diag = jax.tree_util.tree_map(average, (loss, diag))
    finite = bool(jnp.isfinite(loss)) and all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads))
    if not finite:
      raise FloatingPointError("Nonfinite GCAFS loss or gradients; update aborted")
    updates, self.opt_state = self._update(grads, self.opt_state, self.params)
    self.params = optax.apply_updates(self.params, updates)
    self.state = state
    self.step += 1
    return {n: float(v) for n, v in diag.items()}

  def evaluate(self, batch):
    """Evaluate metrics on one batch without changing trainer state.

    Args:
      batch: ``(inputs, targets, forcings, geometry)`` validation batch.

    Returns:
      Dictionary mapping diagnostic names to Python floats.
    """
    _, (diag, _) = self._evaluate(self.params, self.state, self.key, *batch)
    return {n: float(v) for n, v in diag.items()}

  def predict(self, inputs, targets_template, forcings):
    """Return a physical-unit forecast from inputs and known forcings.

    Args:
      inputs: Model input dataset containing the required autoregressive
        history and static predictors.
      targets_template: Dataset providing target variable names, dimensions,
        coordinates, and shapes. Its field values are not used as input data.
      forcings: Known future time-varying forcing variables.

    Returns:
      Dataset of predicted fields with units restored from training metadata.
    """
    predictions, _ = self._predict(self.params, self.state, self.key,
                                   inputs, targets_template, forcings)
    for name in predictions:
      predictions[name].attrs['units'] = self.metadata['units'][name]
    return predictions

  def save(self, path, sampler=None):
    """Atomically write model, optimizer, RNG, and optional sampler state.

    Args:
      path: Destination checkpoint file.
      sampler: Optional cycle sampler whose random generator state should be
        included for reproducible resume.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(metadata=self.metadata, params=jax.device_get(self.params),
                   state=jax.device_get(self.state), opt_state=jax.device_get(self.opt_state),
                   key=np.asarray(self.key), step=self.step,
                   statistics=self.statistics,
                   sampler_state=sampler.rng.bit_generator.state if sampler else None)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
      pickle.dump(payload, stream)
    os.replace(temporary, path)

  def restore(self, path, sampler=None):
    """Restore a compatible checkpoint and optional sampler random state.

    Args:
      path: Trusted local checkpoint file previously written by ``save``.
      sampler: Optional cycle sampler whose random generator state should be
        restored when the checkpoint contains it.

    Raises:
      ValueError: If checkpoint metadata, model tree structure, or parameter
        shapes do not match the current trainer.
    """
    # Pickle can execute code while loading, so checkpoint files must come from
    # a trusted training run.
    with open(path, 'rb') as stream:
      payload = pickle.load(stream)
    if payload['metadata'] != self.metadata:
      raise ValueError("Incompatible GCAFS checkpoint configuration, statistics, or ancillary data")
    if jax.tree_util.tree_structure(payload['params']) != jax.tree_util.tree_structure(self.params):
      raise ValueError("Incompatible parameter structure")
    for old, new in zip(jax.tree_util.tree_leaves(payload['params']), jax.tree_util.tree_leaves(self.params)):
      if old.shape != new.shape:
        raise ValueError("Incompatible parameter shapes")
    self.params, self.state, self.opt_state = payload['params'], payload['state'], payload['opt_state']
    self.key, self.step = jnp.asarray(payload['key']), payload['step']
    if sampler and payload['sampler_state'] is not None:
      sampler.rng.bit_generator.state = payload['sampler_state']
