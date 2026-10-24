"""Acceptance tests for GCAFS data, physics, GRIB decoding, and training.

Synthetic fixtures keep the tests independent of operational archives while
exercising the same coordinates, metadata, and execution paths as the pipeline.
"""
import dataclasses
import io
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr

from graphcast import checkpoint, data_utils, gcafs, gcafs_data, gcafs_losses
from graphcast import gcafs_prepare, gcafs_training, graphcast, xarray_jax


def fixture_data():
  """Create a small complete forecast dataset and matching GCAFS task.

  Returns:
    Tuple of the synthetic xarray dataset and its task configuration.
  """
  task = gcafs.make_task(2, soil_layers=2, hybrid_levels=2, pressure_levels=(500, 850))
  coords = dict(init=np.array(['2020-01-31T18', '2020-02-01T00'], dtype='datetime64[ns]'),
                lead=np.arange(5)*np.timedelta64(3, 'h'), lat=[-60., 0., 60.], lon=[0., 90., 180., 270.],
                hybrid=[1, 2], level=[500, 850], soil_layer=[0, 1], land_class=[0, 1])
  ds = xr.Dataset(coords=coords, attrs=dict(source='synthetic', ancillary_version='test-v1', ancillary_provenance='synthetic fixtures'))
  rng = np.random.default_rng(12)
  target_dims = dict(task.target_variable_dims)
  for name in task.input_variables:
    if name in graphcast.GENERATED_FORCING_VARS:
      continue
    dims = ('lat', 'lon') if name in gcafs.static_variables(task) else ('init', 'lead', 'lat', 'lon')
    extra = target_dims.get(name, ())
    if name in ('soil_moisture', 'soil_temperature'):
      extra = ('soil_layer',)
    if name == 'land_cover_fraction':
      extra = ('land_class',)
    dims += extra
    shape = tuple(len(coords[d]) for d in dims)
    value = rng.uniform(1, 2, shape).astype(np.float32)
    units = '1'
    if name in gcafs.AEROSOLS:
      value *= 1e-9
      units = 'kg kg-1'
    elif name == 'surface_pressure':
      value *= 6e4
      units = 'Pa'
    if name == 'land_cover_fraction':
      value[:] = 0.5
    ds[name] = xr.DataArray(value, dims=dims, attrs={'units': units})
  ds['layer_air_mass'] = xr.DataArray(np.full((2,3,4), 1e8, dtype=np.float32), dims=('hybrid', 'lat', 'lon'), attrs={'units': 'kg'})
  return gcafs_data.add_clock_features(ds), task


def test_cycle_sampling_mixed_axes_and_statistics():
  """Check sampling preserves static maps and distinct vertical dimensions."""
  ds, task = fixture_data()
  gcafs_data.validate_dataset(ds, task)
  stats = gcafs_data.normalization_statistics(ds.isel(init=[0]), task)
  assert set(stats[3]) == set(gcafs.AEROSOLS)
  assert set(stats[4]) == set((*gcafs.AEROSOLS, gcafs.AOD))
  assert bool((stats[4].dust_1 > 0).all())
  # Model residual scales are dimensionless log-space values; objective scales
  # remain in the physical concentration units.
  assert float(stats[2].dust_1.mean()) > 1e-3
  assert float(stats[5].dust_1.mean()) < 1e-8
  sampler = gcafs_data.CycleSampler(ds, task, steps=2, batch_size=2)
  inputs, targets, forcings, geometry = sampler.sample([0, 2])
  assert inputs.sizes['time'] == 2 and targets.sizes['time'] == 2
  assert targets.dust_1.sizes['hybrid'] == 2 and targets.temperature.sizes['level'] == 2
  assert 'time' not in inputs.population_density.dims
  assert 'batch' not in inputs.land_cover_fraction.dims
  assert 'soil_layer' in forcings.soil_moisture.dims
  np.testing.assert_array_equal(geometry.time, targets.time)
  np.testing.assert_array_equal(targets.dust_1.isel(batch=1), ds.dust_1.isel(init=1, lead=slice(2,4)).transpose('lead','lat','lon','hybrid'))
  with pytest.raises(ValueError, match='Insufficient'):
    gcafs_data.CycleSampler(ds, task, steps=4)


@pytest.mark.parametrize('bad', ['missing', 'nan', 'units', 'fractions', 'geometry', 'time', 'negative'])
def test_invalid_data_fail_closed(bad):
  """Verify malformed prepared inputs are rejected rather than repaired.

  Args:
    bad: Name of the fixture defect to inject.
  """
  ds, task = fixture_data()
  if bad == 'missing':
    ds = ds.drop_vars('soil_moisture')
  elif bad == 'nan':
    ds['dust_erodibility'][:] = np.nan
  elif bad == 'units':
    ds.dust_1.attrs['units'] = 'unknown'
  elif bad == 'fractions':
    ds.land_cover_fraction[:] = 1
  elif bad == 'geometry':
    ds.layer_air_mass[:] = -1
  elif bad == 'time':
    ds = ds.assign_coords(lead=np.arange(5)*np.timedelta64(6, 'h'))
  elif bad == 'negative':
    ds['dust_1'][:] = -1e-9
  with pytest.raises((ValueError, KeyError)):
    gcafs_data.validate_dataset(ds, task)


def test_physical_integrals_and_units():
  """Check aerosol mass integration for mixing-ratio and density units."""
  coords = dict(batch=[0], time=[0,1], hybrid=[1,2], lat=[-60,0,60], lon=[0,90,180,270])
  field = xr.DataArray(np.ones((1,2,2,3,4)), dims=tuple(coords), coords=coords, attrs={'units':'kg kg-1'})
  geom = xr.Dataset({'layer_air_mass': xr.ones_like(field)*2, 'cell_volume': xr.ones_like(field)*4})
  np.testing.assert_allclose(gcafs_losses.physical_mass(field, gcafs_losses.mass_measure(field, geom)), [[48,48]])
  field.attrs['units'] = 'kg m-3'
  np.testing.assert_allclose(gcafs_losses.physical_mass(field, gcafs_losses.mass_measure(field, geom)), [[96,96]])
  field.attrs['units'] = 'ug m-3'
  np.testing.assert_allclose(gcafs_losses.physical_mass(field, gcafs_losses.mass_measure(field, geom)), [[96e-9,96e-9]])


def test_log1p_encoding_decoding_is_nonnegative_and_differentiable():
  """Ensure log1p encoding and decoding stay nonnegative and differentiable.

  The wrapper must encode physical inputs, decode positive aerosol and AOD
  outputs, and leave unrelated meteorological outputs unchanged.
  """
  class FixedPredictor:
    """Record model inputs and return a template as a deterministic prediction."""
    def __call__(self, inputs, targets_template, forcings, **kwargs):
      """Record log-space inputs and return log-space test predictions."""
      self.inputs = inputs
      return targets_template

  coordinates = dict(batch=[0], time=[np.timedelta64(3, 'h')], hybrid=[1],
                     lat=[0.], lon=[0.])
  dust = xarray_jax.DataArray(
      jnp.full((1,1,1,1,1), -1e-9), dims=('batch','time','hybrid','lat','lon'),
      coords=coordinates, name='dust_1', attrs={'units':'kg kg-1'})
  aod = xarray_jax.DataArray(
      jnp.full((1,1,1,1), -0.2), dims=('batch','time','lat','lon'),
      coords={k:v for k,v in coordinates.items() if k != 'hybrid'},
      name=gcafs.AOD, attrs={'units':'1'})
  temperature = xarray_jax.DataArray(
      jnp.full((1,1,1,1), -5.), dims=('batch','time','lat','lon'),
      coords={k:v for k,v in coordinates.items() if k != 'hybrid'},
      name='2m_temperature', attrs={'units':'K'})
  template = xarray_jax.Dataset(
      {'dust_1': dust, gcafs.AOD: aod, '2m_temperature': temperature})
  scales = xr.Dataset({
      'dust_1': xr.DataArray([1e-8], dims=('hybrid',), coords={'hybrid':[1]}),
      gcafs.AOD: xr.DataArray(1.),
  })
  log_scales = xr.Dataset({'dust_1': xr.DataArray([0.5], dims=('hybrid',),
                                                   coords={'hybrid':[1]}),
                           gcafs.AOD: xr.DataArray(0.5)})
  model = FixedPredictor()
  transformed = gcafs_training.Log1pConcentrations(model, scales, log_scales)

  physical_inputs = xarray_jax.Dataset({'dust_1': dust*0 + 1e-8})
  transformed(physical_inputs, template, xr.Dataset())
  # Inputs are log1p encoded using the corresponding reference concentration.
  encoded = model.inputs.dust_1
  np.testing.assert_allclose(encoded, np.log(2), rtol=1e-6)

  def predict_dust(value):
    """Decode one scalar log concentration through the output wrapper."""
    field = xarray_jax.DataArray(
        value.reshape((1,1,1,1,1)), coords=coordinates,
        dims=('batch','time','hybrid','lat','lon'), name='dust_1',
        attrs={'units':'kg kg-1'})
    outputs = xarray_jax.Dataset({'dust_1': field, gcafs.AOD: aod,
                                  '2m_temperature': temperature})
    result = transformed(xr.Dataset(), outputs, xr.Dataset())
    return gcafs_losses.array(result.dust_1).sum()

  result = transformed(xr.Dataset(), template, xr.Dataset())
  assert bool((result.dust_1 >= 0).all())
  assert bool((result[gcafs.AOD] >= 0).all())
  np.testing.assert_array_equal(result['2m_temperature'], temperature)
  gradient = jax.grad(predict_dust)(jnp.float32(-1e-9))
  assert np.isfinite(gradient) and gradient > 0


def loss_fixture():
  """Create statistics and one model-ready batch for loss tests.

  Returns:
    Tuple containing the source dataset, task, statistics, and sampled batch.
  """
  ds, task = fixture_data()
  stats = gcafs_data.normalization_statistics(ds, task)
  batch = gcafs_data.CycleSampler(ds, task, steps=2).sample([0])
  return ds, task, stats, batch


def test_losses_zero_mass_perturbation_and_gradients():
  """Check zero-error behavior, differentiability, and mass penalty weighting."""
  _, _, stats, (_, targets, _, geometry) = loss_fixture()
  def evaluate(factor, config=gcafs_losses.LossConfig()):
    """Scale one predicted aerosol field and evaluate the objective."""
    predictions = targets.copy()
    predictions['dust_1'] = xarray_jax.DataArray(
        gcafs_losses.array(targets.dust_1)*factor, dims=targets.dust_1.dims,
        coords=targets.dust_1.coords, attrs=targets.dust_1.attrs)
    return gcafs_losses.objective(predictions, targets, geometry, stats[5], stats[3], jnp.zeros(3), config)
  value, diag = evaluate(1.)
  assert float(value) == 0
  assert float(diag['loss/mass']) == 0
  value, grad = jax.jit(jax.value_and_grad(lambda f: evaluate(f)[0]))(jnp.float32(1.2))
  assert np.isfinite(value) and float(value) > 0 and np.isfinite(grad) and float(grad) > 0
  # The independently weighted mass term cannot be attenuated by task variances.
  p = targets.copy()
  p['dust_1'] = targets.dust_1*2
  p.dust_1.attrs = targets.dust_1.attrs
  low, _ = gcafs_losses.objective(p, targets, geometry, stats[5], stats[3], jnp.full(3,10.), gcafs_losses.LossConfig(mass_weight=0))
  high, diag = gcafs_losses.objective(p, targets, geometry, stats[5], stats[3], jnp.full(3,10.))
  np.testing.assert_allclose(high-low, 0.1*diag['loss/mass'], rtol=1e-4, atol=1e-6)


def test_sinkhorn_geographic_displacement_empty_and_negative():
  """Check spatial divergence responds to displacement and handles empty fields."""
  _, _, _, (_, target, _, geometry) = loss_fixture()
  field = target.dust_1.transpose('batch','time','hybrid','lat','lon').copy()
  field[:] = 0
  field.values[..., 0, 1, 0] = 1e-9
  measure = gcafs_losses.mass_measure(field, geometry)
  config = gcafs_losses.LossConfig(sinkhorn_weight=0.01, sinkhorn_iterations=80, sinkhorn_grid_degrees=90)
  identical = gcafs_losses.spatial_divergence(field, field, measure, 1., config)
  moved = field.roll(lon=1, roll_coords=False)
  shifted = gcafs_losses.spatial_divergence(moved, field, measure, 1., config)
  assert float(identical) == pytest.approx(0, abs=1e-6)
  assert float(shifted) > 0.5
  assert float(gcafs_losses.spatial_divergence(field*0, field, measure, 1., config)) == 0
  def differentiable_shift(fraction):
    """Interpolate between original and displaced predictions for gradients."""
    pred = xarray_jax.DataArray(
        (1-fraction)*gcafs_losses.array(field)+fraction*gcafs_losses.array(moved),
        dims=field.dims, coords=field.coords)
    return gcafs_losses.spatial_divergence(pred, field, measure, 1., config)
  value, gradient = jax.jit(jax.value_and_grad(differentiable_shift))(jnp.float32(0.5))
  assert np.isfinite(value) and np.isfinite(gradient)
  with pytest.raises(Exception, match='nonnegative'):
    gcafs_losses.spatial_divergence(-field, field, measure, 1., config).block_until_ready()


def test_area_conservative_regrid_and_hybrid_geometry():
  """Verify spherical regridding conserves area integral and layer mass."""
  lat, lon = np.arange(-90,91,30.), np.arange(0,360,30.)
  values = np.arange(len(lat)*len(lon)).reshape(len(lat),len(lon)) + 1.
  source = xr.DataArray(values, dims=('lat','lon'), coords={'lat':lat,'lon':lon}, attrs={'units':'1'})
  target_lat, target_lon = np.array([-60.,0.,60.]), np.arange(0,360,90.)
  result = gcafs_prepare.regrid_mean(source, target_lat, target_lon)
  before = float((source*gcafs_prepare.cell_areas(lat,lon)).sum())
  after = float((result*gcafs_prepare.cell_areas(target_lat,target_lon)).sum())
  assert after == pytest.approx(before, rel=1e-12)
  a = xr.DataArray([0.,0.,0.], dims='interface')
  b = xr.DataArray([0.,0.4,1.], dims='interface')
  geometry = gcafs_data.physical_geometry(xr.DataArray(1e5), a,b,xr.DataArray(2.),xr.DataArray(1.2))
  np.testing.assert_allclose(geometry.layer_air_mass, [0.4,0.6]*np.array(2e5/9.80665))
  np.testing.assert_allclose(geometry.cell_volume, geometry.layer_air_mass/1.2)
  # Geometry labels must remain tied to the corresponding aerosol layers.
  with pytest.raises(ValueError, match='interface order'):
    gcafs_prepare._check_geometry_order(geometry, xr.DataArray([2,1],dims='hybrid'))


def test_hybrid_coarsening_preserves_column_aerosol_mass():
  """Verify 64-to-20 layer merging conserves mixing-ratio and volume mass."""
  levels = np.arange(1, 65)
  layer_mass = xr.DataArray(np.arange(2., 66.), dims='hybrid',
                            coords={'hybrid': levels}, attrs={'units':'kg'})
  cell_volume = xr.DataArray(np.arange(3., 67.), dims='hybrid',
                             coords={'hybrid': levels}, attrs={'units':'m3'})
  dust_mixing_ratio = xr.DataArray(
      np.arange(1., 65.)*1e-9, dims='hybrid', coords={'hybrid': levels},
      attrs={'units':'kg kg-1'})
  dust_concentration = xr.DataArray(
      np.arange(1., 65.), dims='hybrid', coords={'hybrid': levels},
      attrs={'units':'ug m-3'})
  source = xr.Dataset({'dust_1': dust_mixing_ratio,
                       'dust_2': dust_concentration,
                       'layer_air_mass': layer_mass,
                       'cell_volume': cell_volume})
  geometry = source[['layer_air_mass', 'cell_volume']]

  coarse, coarse_geometry = gcafs_prepare._coarsen_hybrid_levels(
      source, geometry, target_levels=20)

  assert coarse.sizes['hybrid'] == 20
  np.testing.assert_array_equal(coarse.hybrid, np.arange(1, 21))
  before_mixing = float((dust_mixing_ratio*layer_mass).sum())
  after_mixing = float((coarse.dust_1*coarse_geometry.layer_air_mass).sum())
  before_volume = float((dust_concentration*cell_volume).sum())
  after_volume = float((coarse.dust_2*coarse_geometry.cell_volume).sum())
  np.testing.assert_allclose(after_mixing, before_mixing, rtol=1e-12)
  np.testing.assert_allclose(after_volume, before_volume, rtol=1e-12)


def test_legacy_task_checkpoint_and_extraction():
  """Ensure old task archives and ordinary GraphCast extraction still work."""
  stream = io.BytesIO()
  checkpoint.dump(stream, graphcast.TASK_13)
  stream.seek(0)
  restored = checkpoint.load(stream, graphcast.TaskConfig)
  assert restored == graphcast.TASK_13
  # Old serialized tasks omit new defaulted fields.
  old = io.BytesIO()
  @dataclasses.dataclass
  class OldTask:
    """Minimal pre-extension task schema used to test old checkpoints."""
    input_variables: tuple[str,...]
    target_variables: tuple[str,...]
    forcing_variables: tuple[str,...]
    pressure_levels: tuple[int,...]
    input_duration: str
  checkpoint.dump(old, OldTask(**{k:v for k,v in dataclasses.asdict(graphcast.TASK_13).items() if k not in ('target_variable_dims','extra_dim_sizes')}))
  old.seek(0)
  assert checkpoint.load(old, graphcast.TaskConfig) == graphcast.TASK_13
  gcafs_archive = io.BytesIO()
  task = gcafs.make_task(3)
  checkpoint.dump(gcafs_archive, task)
  gcafs_archive.seek(0)
  assert checkpoint.load(gcafs_archive, graphcast.TaskConfig) == task


def test_real_graph_training_rollout_and_checkpoint_resume(tmp_path):
  """Exercise model initialization, update, forecasting, and exact resume.

  Args:
    tmp_path: Pytest temporary directory used for the checkpoint file.
  """
  ds, task, stats, batch = loss_fixture()
  model = graphcast.ModelConfig(resolution=90, mesh_size=0, latent_size=8,
                               gnn_msg_steps=1, hidden_layers=1,
                               radius_query_fraction_edge_length=1.)
  loss = gcafs_losses.LossConfig()
  optimizer = dict(learning_rate=1e-4, weight_decay=1e-4)
  metadata = gcafs_training.checkpoint_metadata(model, task, stats, loss, ds, optimizer)
  trainer = gcafs_training.Trainer(model, task, stats, loss, metadata, batch, **optimizer)
  weights_before = np.array(trainer.params['~']['task_log_variances'])
  diagnostics = trainer.train_step(batch)
  assert all(np.isfinite(list(diagnostics.values())))
  assert not np.array_equal(weights_before, trainer.params['~']['task_log_variances'])
  sampler = gcafs_data.CycleSampler(ds, task, steps=2)
  path = tmp_path/'checkpoint.pkl'
  trainer.save(path, sampler)
  expected_sample = sampler.generate()[1].dust_1.values
  expected_diag = trainer.train_step(batch)
  expected_params = jax.device_get(trainer.params)
  trainer.restore(path, sampler)
  np.testing.assert_array_equal(sampler.generate()[1].dust_1, expected_sample)
  class TwoIdenticalRanks:
    """MPI stand-in that returns the same gradient from two ranks."""
    def Get_size(self):
      """Return the simulated communicator size."""
      return 2
    def Allreduce(self, source, destination):
      """Simulate sum reduction when both ranks supply the same array."""
      destination[...] = source*2
  restored_diag = trainer.train_step(batch, comm=TwoIdenticalRanks())
  np.testing.assert_allclose(restored_diag['loss/total'], expected_diag['loss/total'], rtol=1e-6)
  assert trainer.step == 2
  for expected, actual in zip(jax.tree_util.tree_leaves(expected_params), jax.tree_util.tree_leaves(trainer.params)):
    np.testing.assert_allclose(actual, expected, rtol=1e-6)
  assert np.isfinite(trainer.evaluate(batch)['loss/total'])
  forecasts = trainer.predict(*batch[:3])
  assert forecasts.dust_1.sizes['time'] == 2
  assert bool((forecasts.dust_1 >= 0).all())
  assert bool((forecasts[gcafs.AOD] >= 0).all())
  assert forecasts.dust_1.attrs['units'] == 'kg kg-1'
  assert gcafs.AOD in forecasts and 'hybrid' not in forecasts[gcafs.AOD].dims
  trainer.metadata = dict(metadata, ancillary_version='incompatible')
  with pytest.raises(ValueError, match='Incompatible'):
    trainer.restore(path)


def write_grib(path, levels=(1,2), surface_type=105):
  """Write a tiny GRIB2 file with controllable levels and surface type.

  Args:
    path: Destination path for the generated GRIB2 fixture.
    levels: First fixed-surface values to encode in each message.
    surface_type: GRIB fixed-surface type to encode. Defaults to hybrid level.
  """
  import datetime
  import grib2io
  with grib2io.open(path, mode='w', save_index=False, use_index=False) as stream:
    for level in levels:
      message = grib2io.Grib2Message(gdtn=0, pdtn=48, drtn=0)
      settings = dict(originatingCenter=7, masterTableInfo=2, localTableInfo=1,
                      discipline=0, parameterCategory=13, parameterNumber=193,
                      typeOfAerosol=62001, scaledValueOfFirstSize=2,
                      scaleFactorOfFirstSize=7, scaledValueOfSecondSize=20,
                      scaleFactorOfSecondSize=7, typeOfFirstFixedSurface=surface_type,
                      valueOfFirstFixedSurface=level*100 if surface_type == 100 else level,
                      typeOfSecondFixedSurface=255,
                      refDate=datetime.datetime(2020,1,31,18), unitOfForecastTime=1,
                      leadTime=datetime.timedelta(hours=3), nx=4, ny=3,
                      shapeOfEarth=6,
                      latitudeFirstGridpoint=60., latitudeLastGridpoint=-60.,
                      longitudeFirstGridpoint=0., longitudeLastGridpoint=270.,
                      gridlengthXDirection=90., gridlengthYDirection=60.)
      for key, value in settings.items():
        setattr(message,key,value)
      message.data = (np.arange(12,dtype=np.float32)+level).reshape(3,4)
      stream.write(message)


def test_grib_decoder_species_units_and_cycle_validation(tmp_path):
  """Check exact aerosol selection, unit validation, and forecast-cycle checks.

  Args:
    tmp_path: Pytest temporary directory for the GRIB2 fixture.
  """
  path = tmp_path/'chem.grib2'
  write_grib(path)
  specs = gcafs_prepare.gefs_chemistry_fields('/unused')
  result = gcafs_prepare.read_fields(path, {'dust_1': specs['dust_1']}, np.datetime64('2020-01-31T18'), 3)
  assert result['dust_1'].sizes['hybrid'] == 2
  assert result['dust_1'].attrs['units'] == 'ug m-3'
  np.testing.assert_array_equal(result['dust_1'].lat, [-60,0,60])
  with pytest.raises(ValueError, match='Wrong forecast'):
    gcafs_prepare.read_fields(path, {'dust_1': specs['dust_1']}, np.datetime64('2020-01-31T18'), 6)
  spec = dict(specs['dust_1'], source_units='kg/kg')
  with pytest.raises(ValueError, match='units'):
    gcafs_prepare.read_fields(path, {'dust_1': spec}, np.datetime64('2020-01-31T18'), 3)
  spec = dict(specs['dust_1'], interval_hours=3)
  with pytest.raises(ValueError, match='accumulation interval'):
    gcafs_prepare.read_fields(path, {'dust_1': spec}, np.datetime64('2020-01-31T18'), 3)
  write_grib(path, levels=(1,1))
  with pytest.raises(ValueError, match='Ambiguous'):
    gcafs_prepare.read_fields(path, {'dust_1': specs['dust_1']}, np.datetime64('2020-01-31T18'), 3)


def test_grib2io_inventory_and_pressure_coordinate(tmp_path):
  """Check inventory serialization and conversion of pressure levels to hPa.

  Args:
    tmp_path: Pytest temporary directory for the GRIB2 fixture.
  """
  path = tmp_path/'pressure.grib2'
  write_grib(path, levels=(500,850), surface_type=100)
  rows = list(gcafs_prepare.inventory(path))
  assert len(rows) == 2
  assert rows[0]['typeOfAerosol'] == 62001
  assert rows[0]['refDate'] == '2020-01-31T18:00:00'
  assert rows[0]['leadTime'] == 3
  json.dumps(rows)  # Table wrappers and datetimes must be JSON serializable.
  spec = gcafs_prepare.gefs_chemistry_fields('/unused')['dust_1']
  spec['filter']['typeOfFirstFixedSurface'] = 100
  spec['dimension'] = 'level'
  result = gcafs_prepare.read_fields(path, {'field':spec}, np.datetime64('2020-01-31T18'),3)
  np.testing.assert_array_equal(result['field'].level,[500,850])


def test_cli_zarr_training_and_resume(tmp_path, monkeypatch, capsys):
  """Exercise the command-line training flow, validation, and resume path.

  Args:
    tmp_path: Pytest temporary directory for synthetic data and outputs.
    monkeypatch: Pytest fixture for replacing configuration-dependent behavior.
    capsys: Pytest fixture for capturing command output.
  """
  import yaml
  import train_gcafs
  ds, _ = fixture_data()
  data_path = tmp_path/'data.zarr'
  ds.to_zarr(data_path, mode='w', consolidated=True)
  config = dict(data=str(data_path), validation_start='2020-02-01T00',
                task=dict(land_cover_classes=2, soil_layers=2, hybrid_levels=2, pressure_levels=[500,850]),
                model=dict(resolution=90, mesh_size=0, latent_size=8, gnn_msg_steps=1,
                           hidden_layers=1, radius_query_fraction_edge_length=1.),
                rollout_steps=2, steps=1, validation_frequency=1, checkpoint=str(tmp_path/'run.pkl'))
  path = tmp_path/'train.yaml'
  path.write_text(yaml.safe_dump(config))
  monkeypatch.setattr('sys.argv', ['train_gcafs.py', '--config', str(path)])
  train_gcafs.main()
  lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
  assert [line['split'] for line in lines] == ['train','validation']
  assert (tmp_path/'run.pkl').exists()
  config.update(resume=True, steps=2)
  path.write_text(yaml.safe_dump(config))
  train_gcafs.main()
  lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
  assert lines[0]['step'] == 2


def test_streaming_preparation_seasonality_and_geometry(tmp_path, monkeypatch):
  """Check staged preparation aligns seasonality and derived geometry.

  Args:
    tmp_path: Pytest temporary directory for input and output stores.
    monkeypatch: Pytest fixture for substituting deterministic GRIB decoding.
  """
  ds, task = fixture_data()
  output_task = gcafs.make_task(2, soil_layers=2, hybrid_levels=1,
                               pressure_levels=(500,850))
  ancillary = ds[list(gcafs.static_variables(task))].copy()
  ancillary['leaf_area_index'] = xr.concat(
      [xr.ones_like(ds.vegetation_cover)*m for m in range(1,13)],
      dim=xr.IndexVariable('month', range(1,13)))
  ancillary.leaf_area_index.attrs['units'] = '1'
  path = tmp_path/'ancillary.nc'
  ancillary.to_netcdf(path)
  source_names = set(task.input_variables) - set(gcafs.static_variables(task)) - set(gcafs.SEASONAL) - set(graphcast.GENERATED_FORCING_VARS)
  source_names.add('layer_air_mass')
  def read(path, specs, initialization, lead, allow_missing=False):
    """Return deterministic fields for one synthetic cycle and forecast lead."""
    frame = ds.sel(init=initialization, lead=np.timedelta64(lead,'h'), drop=True)
    return {n: frame[n] for n in specs}
  monkeypatch.setattr(gcafs_prepare, 'read_fields', read)
  manifest = dict(task=dict(land_cover_classes=2, soil_layers=2, hybrid_levels=1, pressure_levels=[500,850]),
                  resolution=90, initializations=['2020-01-31T18','2020-02-01T00'], leads_hours=[0,3,6],
                  ancillary=str(path), fields={n: {'path':'unused.grib2'} for n in source_names})
  output = tmp_path/'prepared.zarr'
  gcafs_prepare.prepare(manifest, output)
  with xr.open_zarr(output) as result:
    gcafs_data.validate_dataset(result, output_task)
    assert result.sizes['init'] == 2
    assert result.sizes['hybrid'] == 1
    assert float(result.leaf_area_index.isel(init=0,lead=0).mean().compute()) == 1
    assert float(result.leaf_area_index.isel(init=0,lead=2).mean().compute()) == 2
    assert set(result.layer_air_mass.dims) == {'init','lead','hybrid','lat','lon'}
    source_burden = (ds.dust_1.isel(init=0, lead=1) *
                     ds.layer_air_mass).sum('hybrid')
    source_burden = gcafs_prepare.regrid_mean(
        source_burden, result.lat.values, result.lon.values)
    prepared_burden = (result.dust_1.isel(init=0, lead=1) *
                       result.layer_air_mass.isel(init=0, lead=1)).sum('hybrid')
    xr.testing.assert_allclose(source_burden, prepared_burden)
