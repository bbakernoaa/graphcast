"""Explicit GRIB selectors and conservative regular-grid preparation for GCAFS.

Selectors must include species, size and wavelength keys where applicable.
Use inventory() to discover the native grib2io attributes in a source file; never
identify an aerosol by its shared GRIB short name alone.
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
  """Selectors verified against the 2026-10-23 NOAA chemistry inventories/GRIB.

  root is a local path template, for example /data/{date}/{hour}. These select
  chemistry only; callers still supply meteorology, surface drivers and geometry.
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
  """JSON-friendly values of native grib2io attributes and table descriptors."""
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
  import grib2io
  with grib2io.open(path, save_index=False, use_index=False) as stream:
    for message in stream:
      yield _metadata(message, INVENTORY_KEYS)


def _axis_bounds(centers, latitude=False):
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
  """Spherical area-average; preserves column integral and category fractions."""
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
  phi = np.sin(np.deg2rad(_axis_bounds(lat, True)))
  lam = np.deg2rad(_axis_bounds(lon))
  return xr.DataArray(6371000.0**2 * np.diff(phi)[:, None]*np.diff(lam)[None, :],
                      dims=('lat', 'lon'), coords={'lat': lat, 'lon': lon}, attrs={'units': 'm2'})


def _check_geometry_order(geometry, aerosol_levels):
  if not np.array_equal(geometry.hybrid.values, aerosol_levels.values):
    raise ValueError('Hybrid interface order does not match the aerosol level coordinates')
  return geometry


def read_fields(path, specifications, initialization, lead, allow_missing=False):
  """Read a file once and reject ambiguous selectors, units, or forecast cycles."""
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
          level /= 100  # Native GRIB pressure is Pa; the task coordinate is hPa.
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
  """Stage one lead at a time on disk, then write a lazily assembled dataset."""
  Path(output).parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(prefix='gcafs-prepare-', dir=Path(output).parent) as directory:
    _prepare(manifest, output, Path(directory))


def _prepare(manifest, output, staging):
  """Manifest supplies exact selectors and local GRIB paths, without guessing."""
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
      # Shared nonspatial axes must agree; xarray's outer join would hide gaps.
      frame = xr.merge([xr.Dataset({n: f}) for n, f in fields.items()], join='exact')
      valid = initialization + np.timedelta64(int(lead), 'h')
      month = int(np.datetime_as_string(valid, unit='D')[5:7])
      for name in gcafs.SEASONAL:
        frame[name] = regrid_mean(ancillary[name].sel(month=month, drop=True), lat, lon)
      frame = frame.expand_dims(init=[initialization], lead=[np.timedelta64(int(lead), 'h')])
      # A single zero lead otherwise gets encoded as integer days, truncating
      # later 3-hour appends. Set stable CF units before the first write.
      frame.lead.encoding.update(units='hours', dtype='int64')
      frame.init.encoding.update(units='hours since 1970-01-01', dtype='int64')
      frame.to_zarr(store, mode='w' if lead_index == 0 else 'a',
                    append_dim=None if lead_index == 0 else 'lead', consolidated=False)
    cycles.append(xr.open_zarr(store, consolidated=False))
  dataset = xr.merge([xr.concat(cycles, dim='init', join='exact'), static], join='exact')
  # Geometry can be supplied explicitly as cell_volume/layer_air_mass, or built
  # from documented hybrid coefficients and optional model-level air density.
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
  dataset.attrs.update({k: ancillary.attrs[k] for k in ('ancillary_version', 'ancillary_provenance')})
  dataset.attrs['source'] = json.dumps(manifest, sort_keys=True)
  dataset = gcafs_data.add_clock_features(dataset)
  gcafs_data.validate_dataset(dataset, task)
  # Chunk a forecast cycle and short lead window; prevent cross-cycle sampling.
  chunks = {'init': 1, 'lead': min(4, len(leads)), 'lat': 90, 'lon': 180}
  dataset = dataset.chunk(chunks)
  dataset.to_zarr(output, mode='w', consolidated=True)


def main():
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
