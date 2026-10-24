"""Cycle-safe sampling, strict ancillary validation, and train-only statistics."""
import dataclasses

import numpy as np
import xarray as xr

from graphcast import data_utils, gcafs
from graphcast.gcafs_losses import mass_measure

STEP = np.timedelta64(3, "h")


def add_clock_features(dataset):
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
  """Required data fail closed; no zero-filling, vertical guessing, or clipping."""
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
  return dataset


def normalization_statistics(training, task, mass_floor_kg=1.0):
  """Only call on the training split. Retain vertical/category coordinates."""
  if mass_floor_kg <= 0:
    raise ValueError("Mass scale floor must be positive")
  means, stds, diffs, masses = {}, {}, {}, {}
  for name in task.input_variables:
    field = training[name]
    reduce = [d for d in ("init", "lead", "lat", "lon") if d in field.dims]
    means[name] = field.mean(reduce)
    floor = np.maximum(abs(means[name])*1e-6, 1e-20)
    stds[name] = np.maximum(field.std(reduce), floor)
    if name in task.target_variables:
      difference = field.diff("lead")
      diffs[name] = np.maximum(difference.std(reduce), np.maximum(stds[name]*1e-3, floor))
    if name in gcafs.AEROSOLS:
      measure = mass_measure(field, training)
      burden = (field*measure).sum(("hybrid", "lat", "lon"))
      masses[name] = np.maximum(abs(burden).mean(), mass_floor_kg)
  return tuple(xr.Dataset(values).compute() for values in (means, stds, diffs, masses))


class CycleSampler:
  """Sample contiguous windows without crossing initialization boundaries."""
  def __init__(self, dataset, task, steps=1, batch_size=1, seed=0, rank=0, size=1):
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
    # Static maps remain invariant across samples and are not autoregressive state.
    for name in gcafs.static_variables(self.task):
      data[name] = data[name].isel(batch=0, drop=True)
    if 'batch' not in data.datetime.dims:
      data = data.assign_coords(datetime=data.datetime.expand_dims(batch=data.batch))
    inputs, targets, forcings = data_utils.extract_inputs_targets_forcings(
        data, target_lead_times=slice('3h', f'{self.steps*3}h'), **dataclasses.asdict(self.task))
    geometry_keys = [k for k in ('layer_air_mass', 'cell_volume') if k in data]
    # Extraction shifts the forecast clock; apply exactly the same shift to geometry.
    geometry = data[geometry_keys].assign_coords(time=data.time.values - STEP)
    geometry = geometry.sel(time=targets.time).drop_vars('datetime', errors='ignore')
    return tuple(x.compute() for x in (inputs, targets, forcings, geometry))

  def generate(self):
    return self.sample(self.rng.integers(len(self.windows), size=self.batch_size))

  def batches(self):
    for start in range(0, len(self.windows), self.batch_size):
      yield self.sample(range(start, min(start+self.batch_size, len(self.windows))))


def physical_geometry(surface_pressure, a_interfaces, b_interfaces, cell_area, density=None):
  """Construct positive layer mass from documented hybrid A [Pa], B and area [m2].

  Interface ordering is retained; the caller must align the resulting hybrid
  indices with the chemistry archive. Density [kg/m3] is required for volume.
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
