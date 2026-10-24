"""Prepare grib2io source data for GCAFS model training.

The module provides strict GRIB message selection, spherical area-conservative
regridding, ancillary geometry construction, and streaming Zarr output. Selectors
must distinguish aerosol species, size bins, wavelength, and forecast metadata
where those keys apply. Use :func:`inventory` to inspect a source file before
building a manifest; a shared GRIB short name is not a unique aerosol identity.
"""
import json
from pathlib import Path
import tempfile

import numpy as np
import xarray as xr

from graphcast import gcafs, gcafs_data

INVENTORY_KEYS = ('shortName', 'fullName', 'units', 'typeOfFirstFixedSurface',
                  'valueOfFirstFixedSurface', 'typeOfSecondFixedSurface',
                  'valueOfSecondFixedSurface',
                  'discipline', 'parameterCategory', 'parameterNumber',
                  'originatingCenter', 'masterTableInfo', 'localTableInfo',
                  'refDate', 'leadTime', 'duration', 'typeOfStatisticalProcessing',
                  'typeOfAerosol', 'scaledValueOfFirstSize',
                  'scaleFactorOfFirstSize', 'scaledValueOfSecondSize',
                  'scaleFactorOfSecondSize', 'scaledValueOfFirstWavelength',
                  'scaleFactorOfFirstWavelength', 'scaledValueOfSecondWavelength',
                  'scaleFactorOfSecondWavelength')


def gefs_chemistry_fields(root):
  """Return verified NOAA GEFS chemistry selectors for a local path template.

  Args:
    root: Root path template containing ``{date}`` and ``{hour}`` fields, for
      example ``/data/{date}/{hour}``.

  Returns:
    Mapping from each GCAFS aerosol or AOD variable to its source path template,
    exact GRIB selector, source units, output units, and vertical dimension
    metadata.

  Notes:
    Selectors were checked against NOAA chemistry inventories and GRIB files on
    2026-10-23. They cover chemistry only; callers must provide meteorology,
    surface drivers, and mass geometry separately.
  """
  path = root + '/chem/pgrb2ap5/gefs.chem.t{hour}z.a3d_0p50.f{lead:03d}.grib2'
  identities = []
  for lo, hi in zip((2,20,36,60,120), (20,36,60,120,200)):
    identities.append((62001, lo,7,hi,7))
  identities.extend([(62008,6,8,20,8), (62008,2,7,10,7),
                     (62008,10,7,30,7), (62008,30,7,100,7), (62008,100,7,200,7),
                     (62006,139,9,0,0), (62016,424,10,0,0), (62015,424,10,0,0),
                     (62014,236,10,0,0), (62013,236,10,0,0)])
  fields = {}
  keys = ('typeOfAerosol', 'scaledValueOfFirstSize', 'scaleFactorOfFirstSize',
          'scaledValueOfSecondSize', 'scaleFactorOfSecondSize')
  for name, identity in zip(gcafs.AEROSOLS, identities):
    fields[name] = dict(path=path, filter=dict(zip(keys, identity), typeOfFirstFixedSurface=105, discipline=0, parameterCategory=13),
                        dimension='hybrid', source_units='µg m-3', units='ug m-3')
  fields[gcafs.AOD] = dict(
      path=root+'/chem/pgrb2ap25/gefs.chem.t{hour}z.a2d_0p25.f{lead:03d}.grib2',
      filter=dict(discipline=0, parameterCategory=20, parameterNumber=102,
                  typeOfFirstFixedSurface=10, typeOfAerosol=62000,
                  scaledValueOfFirstSize=20, scaleFactorOfFirstSize=6,
                  scaledValueOfSecondSize=0, scaleFactorOfSecondSize=0,
                  scaledValueOfFirstWavelength=545, scaleFactorOfFirstWavelength=9,
                  scaledValueOfSecondWavelength=565, scaleFactorOfSecondWavelength=9),
      source_units='Numeric', units='1')
  return fields


def _metadata(message, keys):
  """Read selected grib2io metadata as JSON-compatible Python values.

  Args:
    message: Open grib2io message.
    keys: Attribute names to retrieve from the message.

  Returns:
    Dictionary of available metadata. Datetimes become ISO strings, timedeltas
    become forecast hours, NumPy scalars become Python scalars, and absent
    attributes are omitted.
  """
  import datetime
  result = {}
  for key in keys:
    try:
      value = getattr(message, key)
      value = getattr(value, 'value', value)
      if isinstance(value, datetime.datetime):
        value = value.isoformat()
      elif isinstance(value, datetime.timedelta):
        value = value.total_seconds()/3600
      elif isinstance(value, np.generic):
        value = value.item()
      result[key] = value
    except (AttributeError, KeyError):
      pass
  return result


def inventory(path):
  """Yield selector-relevant metadata for every message in a GRIB2 file.

  Args:
    path: Path to a local GRIB2 file readable by grib2io.

  Yields:
    JSON-compatible metadata dictionaries for each message in file order.
  """
  import grib2io
  with grib2io.open(path, save_index=False, use_index=False) as stream:
    for message in stream:
      yield _metadata(message, INVENTORY_KEYS)


def _axis_bounds(centers, latitude=False):
  """Infer cell edges from increasing, regularly spaced grid centers.

  Args:
    centers: One-dimensional center coordinates in degrees.
    latitude: Whether coordinates are latitudes, in which case inferred edges
      are clipped at the poles. Defaults to False.

  Returns:
    One-dimensional array of cell boundaries.

  Raises:
    ValueError: If fewer than two centers are supplied, spacing is irregular,
      or the centers do not cover the complete latitude or longitude domain.
  """
  centers = np.asarray(centers, dtype=float)
  if len(centers) < 2 or np.any(np.diff(centers) <= 0):
    raise ValueError('Need increasing regular global coordinates')
  spacing = np.diff(centers)
  if not np.allclose(spacing, spacing[0]):
    raise ValueError('Only regular grids are supported')
  edges = np.r_[centers[0]-spacing[0]/2, (centers[:-1]+centers[1:])/2, centers[-1]+spacing[-1]/2]
  if latitude:
    if edges[0] > -90+1e-6 or edges[-1] < 90-1e-6:
      raise ValueError('Latitude grid must cover the globe')
    edges = np.clip(edges, -90, 90)
  elif not np.isclose(edges[-1]-edges[0], 360):
    raise ValueError('Longitude grid must cover 360 degrees')
  return edges


def _overlap_weights(source, target, latitude=False):
  """Compute the fraction of each target cell covered by source cells.

  Latitude overlaps are measured in sine-latitude space, which is proportional
  to spherical area. Longitude overlaps account for periodic wraparound.

  Args:
    source: Increasing source-grid cell centers in degrees.
    target: Increasing target-grid cell centers in degrees.
    latitude: Whether the coordinates are latitudes. Defaults to False.

  Returns:
    Matrix whose rows correspond to target cells and columns to source cells.

  Raises:
    ValueError: If the grids are invalid or source cells do not cover all target
      cells.
  """
  source = _axis_bounds(source, latitude)
  target = _axis_bounds(target, latitude)
  if latitude:
    source, target = np.sin(np.deg2rad(source)), np.sin(np.deg2rad(target))
  weights = np.zeros((len(target)-1, len(source)-1))
  for offset in ((0,) if latitude else (-360, 0, 360)):
    weights += np.maximum(0, np.minimum(target[1:, None], source[None, 1:]+offset)
                           - np.maximum(target[:-1, None], source[None, :-1]+offset))
  weights /= np.diff(target)[:, None]
  if not np.allclose(weights.sum(axis=1), 1):
    raise ValueError('Source grid does not cover target cells')
  return weights


def regrid_mean(field, lat, lon):
  """Area-average a field onto a regular global grid conservatively.

  Args:
    field: xarray field with ``lat`` and ``lon`` dimensions and regular source
      coordinates. Other dimensions are preserved.
    lat: Increasing target latitude centers.
    lon: Increasing target longitude centers in degrees east.

  Returns:
    Field on the target grid with original attributes and dimension order. The
    spherical area integral is preserved for extensive totals and category
    fractions remain area weighted.

  Raises:
    ValueError: If either source or target grid is not regular and global.
  """
  field = field.sortby('lat').assign_coords(lon=field.lon % 360).sortby('lon')
  if np.array_equal(field.lat, lat) and np.array_equal(field.lon, lon):
    return field
  wlat = xr.DataArray(_overlap_weights(field.lat.values, lat, True),
                     dims=('lat', 'source_lat'), coords={'lat': lat})
  wlon = xr.DataArray(_overlap_weights(field.lon.values, lon),
                     dims=('lon', 'source_lon'), coords={'lon': lon})
  source = field.rename(lat='source_lat', lon='source_lon')
  result = xr.dot(xr.dot(source, wlat, dim='source_lat'), wlon, dim='source_lon')
  result.attrs = field.attrs.copy()
  return result.transpose(*field.dims)


def cell_areas(lat, lon):
  """Calculate spherical grid-cell areas for a regular latitude-longitude grid.

  Args:
    lat: Increasing latitude cell centers in degrees.
    lon: Increasing longitude cell centers in degrees.

  Returns:
    DataArray of cell areas in square meters with ``lat`` and ``lon``
    dimensions.
  """
  phi = np.sin(np.deg2rad(_axis_bounds(lat, True)))
  lam = np.deg2rad(_axis_bounds(lon))
  return xr.DataArray(6371000.0**2 * np.diff(phi)[:, None]*np.diff(lam)[None, :],
                      dims=('lat', 'lon'), coords={'lat': lat, 'lon': lon}, attrs={'units': 'm2'})


def _check_geometry_order(geometry, aerosol_levels):
  """Ensure derived geometry layers align with the aerosol archive levels.

  Args:
    geometry: Geometry dataset with a ``hybrid`` coordinate.
    aerosol_levels: Coordinate values defining the archive's aerosol layer
      order.

  Returns:
    ``geometry`` unchanged when the two orders match.

  Raises:
    ValueError: If geometry layers would be associated with different aerosol
      levels.
  """
  if not np.array_equal(geometry.hybrid.values, aerosol_levels.values):
    raise ValueError('Hybrid interface order does not match the aerosol level coordinates')
  return geometry


def _coarsen_hybrid_levels(dataset, geometry, target_levels):
  """Merge adjacent native layers while preserving aerosol column burden.

  Source layers are divided into nearly equal, contiguous groups. Aerosol
  concentrations are averaged with air-mass weights for mixing ratios or cell-
  volume weights for volumetric concentrations. Geometry is summed over the
  same groups, so the resulting coarse layers retain each species' integrated
  column mass.

  Args:
    dataset: Prepared dataset with native aerosol fields on ``hybrid``.
    geometry: Dataset with native ``layer_air_mass`` and/or ``cell_volume``
      aligned to the aerosol hybrid coordinate.
    target_levels: Number of coarsened layers to produce.

  Returns:
    Tuple ``(dataset, geometry)`` with ``target_levels`` hybrid layers labeled
    consecutively from 1.

  Raises:
    ValueError: If the target layer count is invalid, geometry is missing or
      misaligned, or an unsupported variable uses the hybrid dimension.
  """
  source_levels = dataset.sizes.get('hybrid', 0)
  if target_levels < 1 or target_levels > source_levels:
    raise ValueError('Target hybrid level count must be between 1 and the source count')
  if not np.array_equal(dataset.hybrid.values, geometry.hybrid.values):
    raise ValueError('Aerosol and mass geometry hybrid coordinates must match')
  if target_levels == source_levels:
    return dataset, geometry
  if not any(name in geometry for name in ('layer_air_mass', 'cell_volume')):
    raise ValueError('Vertical coarsening requires layer air mass or cell volume')

  quotient, remainder = divmod(source_levels, target_levels)
  groups, start = [], 0
  for index in range(target_levels):
    width = quotient + (1 if index < remainder else 0)
    groups.append((start, start + width))
    start += width
  new_levels = np.arange(1, target_levels + 1)

  def combine(field, weights=None):
    """Aggregate a hybrid field over the precomputed contiguous groups."""
    values = []
    for level, (first, stop) in zip(new_levels, groups):
      layer = field.isel(hybrid=slice(first, stop))
      if weights is None:
        merged = layer.sum('hybrid')
      else:
        weight = weights.isel(hybrid=slice(first, stop))
        merged = (layer * weight).sum('hybrid') / weight.sum('hybrid')
      merged.attrs = field.attrs.copy()
      values.append(merged.expand_dims(hybrid=[level]))
    return xr.concat(values, dim='hybrid').assign_attrs(field.attrs)

  coarse_geometry = xr.Dataset(attrs=geometry.attrs.copy())
  for name, measure in geometry.data_vars.items():
    if 'hybrid' in measure.dims:
      coarse_geometry[name] = combine(measure)
    else:
      coarse_geometry[name] = measure

  coarse_fields = {}
  for name, field in dataset.data_vars.items():
    if name in geometry:
      continue
    if 'hybrid' not in field.dims:
      continue
    if name in gcafs.AEROSOLS:
      units = field.attrs.get('units', '')
      measure_name = ('layer_air_mass' if units in ('kg kg-1', 'kg/kg')
                      else 'cell_volume' if units in
                      ('kg m-3', 'kg/m3', 'ug m-3', 'µg m-3', 'ug/m3')
                      else None)
      if measure_name is None or measure_name not in geometry:
        raise ValueError(f'Missing compatible mass geometry for {name}')
      coarse_fields[name] = combine(field, geometry[measure_name])
    elif name == 'air_density' and 'cell_volume' in coarse_geometry:
      # Volume-weighted density agrees with the merged layer mass and volume.
      coarse_fields[name] = combine(field, geometry['cell_volume'])
    else:
      raise ValueError(f'No conservative vertical aggregation defined for {name}')

  geometry_names = [name for name in geometry.data_vars if name in dataset]
  auxiliary = dataset.drop_vars(geometry_names, errors='ignore')
  if 'hybrid' in auxiliary.dims:
    auxiliary = auxiliary.drop_dims('hybrid')
  coarse_dataset = xr.merge(
      [auxiliary, xr.Dataset(coarse_fields, coords={'hybrid': new_levels})],
      join='exact', compat='equals')
  # Attach geometry after the fields have been rebuilt on the new coordinate.
  coarse_dataset = xr.merge(
      [coarse_dataset, coarse_geometry.assign_coords(hybrid=new_levels)],
      join='exact', compat='equals')
  coarse_dataset.attrs = dataset.attrs.copy()
  return coarse_dataset, coarse_geometry.assign_coords(hybrid=new_levels)


def read_fields(path, specifications, initialization, lead, allow_missing=False):
  """Decode selected fields from a GRIB2 file using exact message metadata.

  Args:
    path: Local GRIB2 file path.
    specifications: Mapping of output variable names to selector dictionaries.
      Each selector must include a ``filter`` plus expected source and output
      units; ``dimension`` and scaling options are optional.
    initialization: Expected forecast reference time.
    lead: Expected forecast lead in hours.
    allow_missing: If True, omit selectors with no matching message. Defaults
      to False.

  Returns:
    Dictionary mapping requested variable names to decoded xarray DataArrays.
    Vertically indexed fields are sorted by their level coordinate.

  Raises:
    ValueError: If a selected message has the wrong cycle, lead, accumulation,
      grid layout, or units, or if selectors produce missing or ambiguous
      levels.
  """
  import datetime
  import grib2io
  matches = {name: [] for name in specifications}
  with grib2io.open(path, save_index=False, use_index=False) as stream:
    for message in stream:
      for name, spec in specifications.items():
        selectors = spec['filter']
        if _metadata(message, selectors) != selectors:
          continue
        if np.datetime64(message.refDate, 'ns') != np.datetime64(initialization, 'ns') or message.leadTime != datetime.timedelta(hours=int(lead)):
          raise ValueError(f'Wrong forecast cycle/lead for {name}')
        interval = spec.get('interval_hours', 3 if name == 'total_precipitation_3hr' else None)
        if interval is not None and (
            message.duration != datetime.timedelta(hours=0 if int(lead) == 0 else interval) or
            _metadata(message, ('typeOfStatisticalProcessing',)).get('typeOfStatisticalProcessing') != 1):
          raise ValueError(f'Wrong accumulation interval for {name}')
        if message.gdtn != 0:
          raise ValueError('Expected a regular latitude-longitude GRIB grid')
        if message.units != spec['source_units']:
          raise ValueError(f"Unexpected GRIB units for {name}: {message.units}")
        latitude, longitude = message.grid()
        if not np.allclose(latitude, latitude[:, :1]) or not np.allclose(longitude, longitude[:1, :]):
          raise ValueError('Unsupported GRIB scanning layout')
        values = np.ma.filled(message.data, np.nan)
        field = xr.DataArray((values*spec.get('scale', 1)+spec.get('offset', 0)).astype(np.float32), dims=('lat', 'lon'),
                             coords={'lat': latitude[:, 0], 'lon': longitude[0] % 360}, attrs={'units': spec['units']})
        field = field.sortby('lat').sortby('lon')
        level = getattr(message, spec.get('level_key', 'valueOfFirstFixedSurface'))
        level = getattr(level, 'value', level)
        if spec.get('dimension') == 'level' and spec.get('level_key', 'valueOfFirstFixedSurface') == 'valueOfFirstFixedSurface':
          if _metadata(message, ('typeOfFirstFixedSurface',))['typeOfFirstFixedSurface'] != 100:
            raise ValueError('Meteorological level must be an isobaric surface')
          # GRIB encodes pressure in Pa, while GraphCast pressure coordinates
          # use hPa; convert before matching task levels.
          level /= 100
        matches[name].append((level, field))
  result = {}
  for name, fields in matches.items():
    spec = specifications[name]
    if not fields:
      if allow_missing:
        continue
      raise ValueError(f'No GRIB messages matched {name} in {path}')
    levels = [level for level, _ in fields]
    if len(set(levels)) != len(levels):
      raise ValueError(f'Ambiguous GRIB selector for {name}; include species/size/wavelength/step metadata')
    if spec.get('dimension'):
      ordered = sorted(fields, key=lambda pair: pair[0])
      result[name] = xr.concat([f for _, f in ordered], dim=xr.IndexVariable(spec['dimension'], [l for l,_ in ordered]), join='exact')
    elif len(fields) == 1:
      result[name] = fields[0][1]
    else:
      raise ValueError(f'Multiple levels selected for 2D field {name}')
  return result


def prepare(manifest, output):
  """Prepare a manifest's forecasts and ancillary inputs into a Zarr dataset.

  Args:
    manifest: Mapping describing task dimensions, source field selectors,
      initialization cycles, leads, ancillary inputs, and output resolution.
    output: Destination Zarr directory.

  Raises:
    ValueError: If the manifest or decoded data violate the preparation
      contract.

  Notes:
    Per-cycle temporary stores limit memory use while the output is assembled.
    Temporary staging data are removed when preparation finishes or fails.
  """
  Path(output).parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(prefix='gcafs-prepare-', dir=Path(output).parent) as directory:
    _prepare(manifest, output, Path(directory))


def _prepare(manifest, output, staging):
  """Run the staged preparation pipeline using an existing scratch directory.

  Args:
    manifest: Fully specified preparation manifest. GRIB fields are selected
      only through explicit metadata filters.
    output: Destination Zarr directory.
    staging: Existing directory for intermediate per-cycle Zarr stores.

  Raises:
    ValueError: If the manifest, source messages, ancillary data, geometry, or
      final dataset fail validation.
  """
  task = gcafs.make_task(**manifest['task'])
  resolution = manifest.get('resolution', 0.5)
  if resolution <= 0 or resolution > 180 or not np.isclose(180/resolution, round(180/resolution)):
    raise ValueError('Resolution must divide 180 degrees')
  lat = np.linspace(-90, 90, round(180/resolution)+1)
  lon = np.arange(round(360/resolution))*resolution
  leads = manifest['leads_hours']
  if len(leads) < 3 or np.any(np.diff(leads) != 3) or any(int(v) != v or v < 0 for v in leads):
    raise ValueError('Manifest leads must be contiguous 3-hour integers')
  ancillary = xr.open_dataset(manifest['ancillary'])
  if not ancillary.attrs.get('ancillary_version') or not ancillary.attrs.get('ancillary_provenance'):
    raise ValueError('Ancillary dataset must document version and provenance')
  static_names = gcafs.static_variables(task)
  missing = set(static_names + gcafs.SEASONAL) - set(ancillary)
  if missing:
    raise ValueError(f'Missing ancillary maps: {missing}')
  static = xr.Dataset({n: regrid_mean(ancillary[n], lat, lon) for n in static_names})
  cycles = []
  for cycle_index, date in enumerate(manifest['initializations']):
    initialization = np.datetime64(date, 'ns')
    clock = np.datetime_as_string(initialization, unit='h')
    store = staging / f'cycle_{cycle_index}.zarr'
    for lead_index, lead in enumerate(leads):
      by_file = {}
      for name, spec in manifest['fields'].items():
        paths = spec['path'] if isinstance(spec['path'], list) else [spec['path']]
        for template in paths:
          path = template.format(date=clock[:10].replace('-', ''), hour=clock[-2:], lead=lead)
          by_file.setdefault(path, {})[name] = spec
      collected = {name: [] for name in manifest['fields']}
      for path, specs in by_file.items():
        for name, value in read_fields(path, specs, initialization, lead, allow_missing=True).items():
          collected[name].append(value)
      fields = {}
      for name, values in collected.items():
        if not values:
          raise ValueError(f'No fields selected for {name}')
        dimension = manifest['fields'][name].get('dimension')
        if len(values) > 1:
          if not dimension:
            raise ValueError(f'Multiple source files matched 2D field {name}')
          value = xr.concat(values, dim=dimension, join='exact')
          if len(np.unique(value[dimension])) != value.sizes[dimension]:
            raise ValueError(f'Duplicate source levels for {name}')
        else:
          value = values[0]
        if dimension == 'level':
          value = value.sel(level=list(task.pressure_levels))
        fields[name] = value
      fields = {name: regrid_mean(field, lat, lon) for name, field in fields.items()}
      # Exact joins reject missing or conflicting level coordinates; an outer
      # join would silently create NaNs that are hard to trace to source files.
      frame = xr.merge([xr.Dataset({n: f}) for n, f in fields.items()], join='exact')
      valid = initialization + np.timedelta64(int(lead), 'h')
      month = int(np.datetime_as_string(valid, unit='D')[5:7])
      for name in gcafs.SEASONAL:
        frame[name] = regrid_mean(ancillary[name].sel(month=month, drop=True), lat, lon)
      frame = frame.expand_dims(init=[initialization], lead=[np.timedelta64(int(lead), 'h')])
      # Zarr appends must retain sub-day lead precision. Explicit CF units keep
      # the first lead (often zero) from forcing later leads into integer days.
      frame.lead.encoding.update(units='hours', dtype='int64')
      frame.init.encoding.update(units='hours since 1970-01-01', dtype='int64')
      frame.to_zarr(store, mode='w' if lead_index == 0 else 'a',
                    append_dim=None if lead_index == 0 else 'lead', consolidated=False)
    cycles.append(xr.open_zarr(store, consolidated=False))
  dataset = xr.merge([xr.concat(cycles, dim='init', join='exact'), static], join='exact')
  # Prefer documented hybrid coefficients when available; they provide time-
  # varying layer mass from surface pressure and optionally cell volume from
  # model-level air density. Explicit geometry may instead arrive in the fields.
  if 'hybrid_a' in ancillary and 'hybrid_b' in ancillary:
    if ancillary.hybrid_a.attrs.get('units') != 'Pa' or ancillary.hybrid_b.attrs.get('units') != '1':
      raise ValueError('Hybrid coefficients require A in Pa and B dimensionless')
    if dataset.surface_pressure.attrs.get('units') != 'Pa':
      raise ValueError('Surface pressure must be in Pa for hybrid geometry')
    if ancillary.hybrid_a.sizes.get('interface') != dataset.sizes['hybrid'] + 1 or ancillary.hybrid_b.sizes.get('interface') != dataset.sizes['hybrid'] + 1:
      raise ValueError('Hybrid A/B coefficients must define exactly one more interface than aerosol levels')
    if 'air_density' in dataset and dataset.air_density.attrs.get('units') not in ('kg m-3', 'kg/m3'):
      raise ValueError('Hybrid air density must be in kg/m3')
    geometry = gcafs_data.physical_geometry(dataset.surface_pressure, ancillary.hybrid_a,
                                            ancillary.hybrid_b, cell_areas(lat, lon), dataset.get('air_density'))
    geometry = _check_geometry_order(geometry, dataset.hybrid)
    dataset = xr.merge([dataset, geometry], join='exact', compat='equals')
  target_hybrid_levels = dict(task.extra_dim_sizes)['hybrid']
  source_hybrid_levels = dataset.sizes.get('hybrid', 0)
  if target_hybrid_levels > source_hybrid_levels:
    raise ValueError('Task requests more aerosol levels than the source archive provides')
  if target_hybrid_levels < source_hybrid_levels:
    geometry_names = [name for name in ('layer_air_mass', 'cell_volume')
                      if name in dataset]
    if not geometry_names:
      raise ValueError('Conservative hybrid-level reduction requires mass geometry')
    dataset, _ = _coarsen_hybrid_levels(
        dataset, dataset[geometry_names], target_hybrid_levels)
  dataset.attrs.update({k: ancillary.attrs[k] for k in ('ancillary_version', 'ancillary_provenance')})
  dataset.attrs['source'] = json.dumps(manifest, sort_keys=True)
  dataset = gcafs_data.add_clock_features(dataset)
  gcafs_data.validate_dataset(dataset, task)
  # Chunk a forecast cycle and short lead window; prevent cross-cycle sampling.
  chunks = {'init': 1, 'lead': min(4, len(leads)), 'lat': 90, 'lon': 180}
  dataset = dataset.chunk(chunks)
  dataset.to_zarr(output, mode='w', consolidated=True)


def main():
  """Run the GRIB inventory, selector-printing, or Zarr preparation CLI."""
  import argparse
  parser = argparse.ArgumentParser(description=__doc__)
  group = parser.add_mutually_exclusive_group(required=True)
  group.add_argument('--inventory', help='Inspect selectors in a local GRIB file')
  group.add_argument('--manifest', help='JSON preparation manifest')
  group.add_argument('--chemistry-template', metavar='ROOT', help='Print verified chemistry field selectors for a local path template')
  parser.add_argument('--output', help='Output Zarr directory')
  args = parser.parse_args()
  if args.inventory:
    for message in inventory(args.inventory):
      print(json.dumps(message))
  elif args.chemistry_template:
    print(json.dumps(gefs_chemistry_fields(args.chemistry_template), indent=2))
  else:
    if not args.output:
      parser.error('--output is required with --manifest')
    with Path(args.manifest).open() as stream:
      prepare(json.load(stream), args.output)


if __name__ == '__main__':
  main()
