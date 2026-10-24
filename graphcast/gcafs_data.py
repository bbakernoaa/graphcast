"""Data validation, temporal sampling, and normalization for GCAFS training.

This module keeps forecast cycles intact while forming autoregressive training
windows, validates the spatial and physical metadata required by the loss, and
computes normalization statistics from the training split only.
"""
import dataclasses

import numpy as np
import xarray as xr

from graphcast import data_utils, gcafs
from graphcast.gcafs_losses import mass_measure

STEP = np.timedelta64(3, "h")


def add_clock_features(dataset):
  """Add the periodic time forcings expected by the GraphCast model.

  Args:
    dataset: Dataset with datetime ``init`` and timedelta ``lead`` coordinates,
      plus a longitude coordinate.

  Returns:
    The input dataset with year- and local-day-progress sine/cosine variables
    and dimensionless unit metadata for generated forcing variables.
  """
  seconds = (dataset.init.values[:, None] + dataset.lead.values[None, :]).astype("datetime64[s]").astype(np.int64)
  year = data_utils.get_year_progress(seconds)
  day = data_utils.get_day_progress(seconds, dataset.lon.values)
  for suffix, function in (("sin", np.sin), ("cos", np.cos)):
    dataset[f"year_progress_{suffix}"] = (("init", "lead"), function(2*np.pi*year).astype(np.float32))
    dataset[f"day_progress_{suffix}"] = (("init", "lead", "lon"), function(2*np.pi*day).astype(np.float32))
  for name in gcafs.gc.GENERATED_FORCING_VARS:
    dataset[name].attrs['units'] = '1'
  return dataset


def validate_dataset(dataset, task, check_values=True):
  """Validate the complete prepared dataset against the task contract.

  Args:
    dataset: Prepared xarray dataset with forecast fields, ancillary maps,
      geometry, coordinates, units, and provenance attributes.
    task: Task configuration defining required fields and extra dimensions.
    check_values: Whether to evaluate lazy arrays for finite values, valid
      land-cover fractions, and positive physical geometry. Defaults to True.

  Returns:
    The same dataset, allowing validation to be used inline in a data pipeline.

  Raises:
    ValueError: If required metadata, coordinates, dimensions, units, values,
      or mass geometry violate the training contract.

  Notes:
    This validation deliberately rejects missing or ambiguous physical inputs
    instead of silently filling, clipping, or inferring them.
  """
  for attr in ("source", "ancillary_version", "ancillary_provenance"):
    if not dataset.attrs.get(attr):
      raise ValueError(f"Missing dataset provenance: {attr}")
  if not np.issubdtype(dataset.init.dtype, np.datetime64) or not np.issubdtype(dataset.lead.dtype, np.timedelta64):
    raise ValueError("init must be datetime and lead must be timedelta")
  if len(dataset.lead) < 3 or not np.all(np.diff(dataset.lead.values) == STEP):
    raise ValueError("Need at least three contiguous 3-hour forecast leads")
  if len(np.unique(dataset.init)) != len(dataset.init) or np.any(np.diff(dataset.init.values) <= np.timedelta64(0, 's')):
    raise ValueError("Initializations must be unique and increasing")
  for dim, size in task.extra_dim_sizes:
    if dataset.sizes.get(dim) != size:
      raise ValueError(f"Wrong size for {dim}: expected {size}")
  if not set(task.pressure_levels).issubset(set(dataset.level.values)):
    raise ValueError("Missing meteorological pressure levels")
  for dim in ("lat", "lon", "hybrid", "level", "soil_layer", "land_class"):
    if len(np.unique(dataset[dim])) != dataset.sizes[dim]:
      raise ValueError(f"Duplicate coordinates on {dim}")
  lat, lon = dataset.lat.values, dataset.lon.values
  if not (np.all(np.diff(lat) > 0) and np.all(np.diff(lon) > 0)):
    raise ValueError("Latitude and longitude must be increasing")
  # Also checks global latitude coverage and regular spacing.
  from graphcast.losses import normalized_latitude_weights
  normalized_latitude_weights(dataset[gcafs.AOD])
  if not np.allclose(np.diff(lon), 360 / len(lon)) or lon[0] < 0 or lon[-1] >= 360:
    raise ValueError("Longitude must be a regular global grid in [0, 360)")
  missing = set(task.input_variables) - set(dataset)
  if missing:
    raise ValueError(f"Missing required fields: {sorted(missing)}")
  target_dims = dict(task.target_variable_dims)
  for name in task.input_variables:
    field = dataset[name]
    if not field.attrs.get("units"):
      raise ValueError(f"Missing units: {name}")
    if name in gcafs.static_variables(task):
      if set(field.dims) & {"init", "lead", "time"}:
        raise ValueError(f"Static field varies in time: {name}")
    elif not {"init", "lead"}.issubset(field.dims):
      raise ValueError(f"Missing forecast axes: {name}")
    if name in task.target_variables:
      expected = {"init", "lead", "lat", "lon", *target_dims.get(name, ())}
      if set(field.dims) != expected:
        raise ValueError(f"Wrong dimensions for {name}: {field.dims}")
    if check_values and not bool(np.isfinite(field).all().compute()):
      raise ValueError(f"Nonfinite values: {name}")
  for name, dims in (("soil_moisture", {"init", "lead", "soil_layer", "lat", "lon"}),
                     ("soil_temperature", {"init", "lead", "soil_layer", "lat", "lon"}),
                     ("land_cover_fraction", {"land_class", "lat", "lon"})):
    if set(dataset[name].dims) != dims:
      raise ValueError(f"Wrong dimensions for {name}")
  if check_values:
    fractions = dataset.land_cover_fraction
    if bool(((fractions < 0) | (fractions > 1)).any().compute()) or not bool((abs(fractions.sum('land_class')-1) < 1e-4).all().compute()):
      raise ValueError("Land-cover fractions must be nonnegative and sum to one")
    for name in gcafs.AEROSOLS:
      if bool((dataset[name] < 0).any().compute()):
        raise ValueError(f"Negative aerosol concentrations: {name}")
      measure = mass_measure(dataset[name], dataset)
      expected = {"init", "lead", "hybrid", "lat", "lon"}
      if set(measure.dims) - expected or not {"hybrid", "lat", "lon"}.issubset(measure.dims):
        raise ValueError("Mass geometry needs hybrid, lat, lon and optional forecast axes")
      # Unit conversion above may erase the name, so inspect source geometry.
      key = "layer_air_mass" if dataset[name].attrs['units'] in ("kg kg-1", "kg/kg") else "cell_volume"
      required_units = "kg" if key == "layer_air_mass" else "m3"
      if dataset[key].attrs.get('units') != required_units:
        raise ValueError(f"{key} must have units {required_units}")
      if not bool((np.isfinite(measure) & (measure > 0)).all().compute()):
        raise ValueError("Mass geometry must be finite and strictly positive")
    if bool((dataset[gcafs.AOD] < 0).any().compute()):
      raise ValueError("Total AOD must be nonnegative")
  return dataset


def normalization_statistics(training, task, mass_floor_kg=1.0):
  """Compute log-space field scales and physical aerosol mass scales.

  Args:
    training: Dataset containing training initializations only.
    task: Task configuration identifying all model inputs and prediction
      targets.
    mass_floor_kg: Lower bound for each aerosol burden scale, in kg. Defaults
      to 1 kg to keep nearly empty species numerically useful.

  Returns:
    A tuple of xarray datasets containing field means, field standard
    deviations, target increment standard deviations, aerosol mass scales, and
    reference scales for log1p-transformed aerosols and AOD, followed by
    physical-unit target increment scales for loss evaluation. Non-reduced
    coordinates such as pressure and hybrid levels are retained.

  Notes:
    Aerosols and AOD are transformed as ``log1p(value / reference_scale)``
    before field and residual statistics are calculated. Reference scales come
    from training means and are retained by species and hybrid level.

  Raises:
    ValueError: If ``mass_floor_kg`` is not positive.
  """
  if mass_floor_kg <= 0:
    raise ValueError("Mass scale floor must be positive")
  means, stds, diffs, masses, log_scales, physical_diffs = {}, {}, {}, {}, {}, {}
  for name in task.input_variables:
    physical_field = training[name]
    field = physical_field
    reduce = [d for d in ("init", "lead", "lat", "lon") if d in field.dims]
    physical_mean = physical_field.mean(reduce)
    physical_floor = np.maximum(abs(physical_mean)*1e-6, 1e-20)
    physical_std = np.maximum(physical_field.std(reduce), physical_floor)
    if name in gcafs.LOG_TRANSFORM_VARIABLES:
      # A training-derived mean provides a species- and level-specific scale;
      # the numerical floor also defines log1p safely for an all-zero field.
      reference = np.maximum(physical_field.mean(reduce), 1e-20)
      log_scales[name] = reference
      field = np.log1p(physical_field / reference)
    means[name] = field.mean(reduce)
    floor = np.maximum(abs(means[name])*1e-6, 1e-20)
    stds[name] = np.maximum(field.std(reduce), floor)
    if name in task.target_variables:
      difference = field.diff("lead")
      diffs[name] = np.maximum(difference.std(reduce), np.maximum(stds[name]*1e-3, floor))
      physical_difference = physical_field.diff("lead")
      physical_diffs[name] = np.maximum(
          physical_difference.std(reduce),
          np.maximum(physical_std*1e-3, physical_floor))
    if name in gcafs.AEROSOLS:
      # Keep burden scales in physical units; only model-space statistics use
      # the log1p-transformed field above.
      measure = mass_measure(physical_field, training)
      burden = (physical_field*measure).sum(("hybrid", "lat", "lon"))
      masses[name] = np.maximum(abs(burden).mean(), mass_floor_kg)
  return tuple(xr.Dataset(values).compute()
               for values in
               (means, stds, diffs, masses, log_scales, physical_diffs))


class CycleSampler:
  """Sample contiguous forecast windows without crossing cycle boundaries.

  A sampled example contains two input frames followed by the requested number
  of prediction frames. Static fields remain outside the batch axis because
  they do not change between examples.
  """
  def __init__(self, dataset, task, steps=1, batch_size=1, seed=0, rank=0, size=1):
    """Initialize a deterministic sampler for one process or MPI rank.

    Args:
      dataset: Validated dataset indexed by ``init`` and ``lead``.
      task: Task configuration used to separate static fields and extract
        model inputs, targets, and forcings.
      steps: Number of forecast steps in each target rollout. Defaults to 1.
      batch_size: Number of sampled windows per generated batch. Defaults to 1.
      seed: Base random seed. Defaults to 0.
      rank: Zero-based process rank for sharding available windows. Defaults to
        0.
      size: Number of participating ranks. Defaults to 1.

    Raises:
      ValueError: If steps or batch size is nonpositive, the dataset has too
        few leads, or this rank receives no windows.
    """
    self.dataset, self.task = dataset, task
    self.steps, self.batch_size = steps, batch_size
    if steps < 1 or batch_size < 1:
      raise ValueError("Positive steps and batch size required")
    windows = dataset.sizes['lead'] - steps - 1
    if windows < 1:
      raise ValueError("Insufficient forecast leads for two inputs and requested rollout")
    self.windows = [(i, s) for i in range(dataset.sizes['init']) for s in range(windows)][rank::size]
    if not self.windows:
      raise ValueError("No windows on this rank")
    self.rng = np.random.default_rng(seed + rank)

  def sample(self, indices):
    """Materialize the selected windows as model-ready xarray datasets.

    Args:
      indices: Integer indices into this sampler's rank-local window list.

    Returns:
      A tuple ``(inputs, targets, forcings, geometry)``. The geometry dataset
      is aligned to target times and contains the physical mass measure used by
      aerosol losses.
    """
    samples = []
    for index in indices:
      cycle, start = self.windows[index]
      sample = self.dataset.isel(init=cycle, lead=slice(start, start+self.steps+2))
      dates = sample.init.values + sample.lead.values
      sample = sample.drop_vars('init').rename(lead='time')
      sample = sample.assign_coords(time=sample.time.values-sample.time.values[0], datetime=('time', dates))
      samples.append(sample)
    data = xr.concat(
        [s.expand_dims(batch=[i]) for i, s in enumerate(samples)], dim='batch',
        data_vars='all', coords='different', compat='equals')
    # Static maps are shared across the batch; duplicating them would waste
    # memory and incorrectly make them look like autoregressive state.
    for name in gcafs.static_variables(self.task):
      data[name] = data[name].isel(batch=0, drop=True)
    if 'batch' not in data.datetime.dims:
      data = data.assign_coords(datetime=data.datetime.expand_dims(batch=data.batch))
    inputs, targets, forcings = data_utils.extract_inputs_targets_forcings(
        data, target_lead_times=slice('3h', f'{self.steps*3}h'), **dataclasses.asdict(self.task))
    geometry_keys = [k for k in ('layer_air_mass', 'cell_volume') if k in data]
    # Target extraction shifts lead times by one input frame. Apply that same
    # shift to geometry so each predicted field uses its matching cell measure.
    geometry = data[geometry_keys].assign_coords(time=data.time.values - STEP)
    geometry = geometry.sel(time=targets.time).drop_vars('datetime', errors='ignore')
    return tuple(x.compute() for x in (inputs, targets, forcings, geometry))

  def generate(self):
    """Draw one batch of windows uniformly with this sampler's random state.

    Returns:
      The ``(inputs, targets, forcings, geometry)`` tuple from ``sample``.
    """
    return self.sample(self.rng.integers(len(self.windows), size=self.batch_size))

  def batches(self):
    """Yield all rank-local windows once in contiguous, possibly short batches.

    Returns:
      An iterator over ``(inputs, targets, forcings, geometry)`` batches.
    """
    for start in range(0, len(self.windows), self.batch_size):
      yield self.sample(range(start, min(start+self.batch_size, len(self.windows))))


def physical_geometry(surface_pressure, a_interfaces, b_interfaces, cell_area, density=None):
  """Derive aerosol layer air mass and optional volume from hybrid coordinates.

  Args:
    surface_pressure: Surface pressure in Pa, generally varying with forecast
      time and horizontal location.
    a_interfaces: Hybrid A coefficients in Pa, with one more interface than
      aerosol layers.
    b_interfaces: Dimensionless hybrid B coefficients aligned with
      ``a_interfaces``.
    cell_area: Horizontal grid-cell area in m².
    density: Optional air density in kg m⁻³. When supplied, cell volume is also
      calculated.

  Returns:
    An xarray dataset containing ``layer_air_mass`` in kg and, when density is
    given, ``cell_volume`` in m³. Interface order is retained as the hybrid
    coordinate order.

  Notes:
    The caller must verify that the returned hybrid order matches the aerosol
    archive before using the geometry in a mass integral.
  """
  pressure = a_interfaces + b_interfaces*surface_pressure
  dp = abs(pressure.diff('interface')).rename(interface='hybrid')
  mass = dp * cell_area / 9.80665
  mass.attrs['units'] = 'kg'
  result = xr.Dataset({'layer_air_mass': mass})
  if density is not None:
    volume = mass / density
    volume.attrs['units'] = 'm3'
    result['cell_volume'] = volume
  return result
