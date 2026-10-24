"""Fresh initialization, joint loss optimization, and compatible GCAFS resume."""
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

from graphcast import autoregressive, gcafs_losses, graphcast, normalization


def wrapped_predictor(model_config, task, statistics):
  means, stds, diffs, _ = statistics
  predictor = graphcast.GraphCast(model_config, task)
  predictor = normalization.InputsAndResiduals(
      predictor, stddev_by_level=stds, mean_by_level=means,
      diffs_stddev_by_level=diffs)
  return autoregressive.Predictor(predictor, gradient_checkpointing=True)


def build_model(model_config, task, statistics, loss_config, units):
  means, stds, diffs, mass_scales = statistics

  @hk.transform_with_state
  def forward(inputs, targets, forcings, geometry):
    predictor = wrapped_predictor(model_config, task, statistics)
    predictions = predictor(inputs, targets, forcings)
    log_variances = hk.get_parameter('task_log_variances', (3,), init=jnp.zeros)
    loss, diagnostics = gcafs_losses.objective(
        predictions, targets, geometry, diffs, mass_scales,
        log_variances, loss_config, aerosol_units=units)
    diagnostics.update(gcafs_losses.forecast_metrics(predictions, targets, inputs))
    return loss, diagnostics
  return forward


def checkpoint_metadata(model_config, task, statistics, loss_config, dataset, optimizer_config):
  digest = hashlib.sha256()
  for stats in statistics:
    for name in sorted(stats):
      digest.update(name.encode())
      digest.update(np.asarray(stats[name]).tobytes())
  return json.loads(json.dumps({
      'format_version': 1, 'model': dataclasses.asdict(model_config),
      'task': dataclasses.asdict(task), 'loss': dataclasses.asdict(loss_config),
      'statistics_sha256': digest.hexdigest(), 'optimizer': optimizer_config,
      'ancillary_version': dataset.attrs['ancillary_version'],
      'ancillary_provenance': dataset.attrs['ancillary_provenance'],
      'source': dataset.attrs['source'],
      'units': {n: dataset[n].attrs['units'] for n in task.input_variables},
      'coordinates': {d: dataset[d].values.tolist() for d in ('lat', 'lon', 'hybrid', 'level', 'soil_layer', 'land_class')},
  }))


class Trainer:
  def __init__(self, model_config, task, statistics, loss_config, metadata,
               example_batch, learning_rate=1e-4, weight_decay=1e-4, seed=0):
    self.model = build_model(model_config, task, statistics, loss_config, metadata['units'])
    @hk.transform_with_state
    def predict(inputs, targets_template, forcings):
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
      (loss, diag), next_state = self.model.apply(params, state, key, *batch)
      return loss, (diag, next_state)
    self._grads = jax.jit(jax.value_and_grad(evaluate, has_aux=True))
    self._evaluate = jax.jit(evaluate)
    self._update = jax.jit(lambda grads, state, params: self.optimizer.update(grads, state, params))

  def train_step(self, batch, comm=None):
    self.key, key = jax.random.split(self.key)
    (loss, (diag, state)), grads = self._grads(self.params, self.state, key, *batch)
    if comm is not None:
      # Host collectives also cover learned loss weights. No MPI calls in JIT.
      def average(x):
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
    _, (diag, _) = self._evaluate(self.params, self.state, self.key, *batch)
    return {n: float(v) for n, v in diag.items()}

  def predict(self, inputs, targets_template, forcings):
    """Return physical-unit forecasts; template values are not used as inputs."""
    predictions, _ = self._predict(self.params, self.state, self.key,
                                   inputs, targets_template, forcings)
    for name in predictions:
      predictions[name].attrs['units'] = self.metadata['units'][name]
    return predictions

  def save(self, path, sampler=None):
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
    # Only load trusted locally produced pickle checkpoints.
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
