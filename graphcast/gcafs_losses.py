"""Differentiable physical-unit GCAFS losses, independent of model wrappers."""
from dataclasses import dataclass
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from graphcast import gcafs, losses, xarray_jax


@dataclass(frozen=True)
class LossConfig:
  mass_weight: float = 0.1
  huber_delta: float = 1.0
  sinkhorn_weight: float = 0.0
  sinkhorn_epsilon: float = 0.05  # Angular distance in radians.
  sinkhorn_iterations: int = 50
  sinkhorn_grid_degrees: float = 5.0
  empty_mass_fraction: float = 1e-8
  log_variance_bound: float = 5.0

  def __post_init__(self):
    if self.mass_weight < 0 or self.sinkhorn_weight < 0:
      raise ValueError("Loss weights must be nonnegative")
    if min(self.huber_delta, self.sinkhorn_epsilon, self.empty_mass_fraction,
           self.log_variance_bound) <= 0 or self.sinkhorn_iterations < 1:
      raise ValueError("Loss scales and iteration counts must be positive")
    if not 0 < self.sinkhorn_grid_degrees <= 90 or not np.isclose(180/self.sinkhorn_grid_degrees, round(180/self.sinkhorn_grid_degrees)):
      raise ValueError("Sinkhorn grid spacing must divide 180 degrees and be at most 90")


def array(value):
  return jnp.asarray(xarray_jax.unwrap_data(value)).astype(jnp.float32)


def mass_measure(variable, geometry, units=None):
  """Return kg of aerosol per unit field value. Geometry already includes area."""
  units = units if units is not None else variable.attrs.get("units", "")
  if units in ("kg kg-1", "kg/kg"):
    return geometry["layer_air_mass"]
  if units in ("kg m-3", "kg/m3"):
    return geometry["cell_volume"]
  if units in ("ug m-3", "µg m-3", "ug/m3"):
    return geometry["cell_volume"] * 1e-9
  raise ValueError(f"Unsupported aerosol units: {units!r}")


def physical_mass(field, measure):
  """Integrate every level and horizontal cell, preserving batch and lead."""
  dims = ("batch", "time", "hybrid", "lat", "lon")
  values = array(field.transpose(*dims))
  weights = array(measure.broadcast_like(field).transpose(*dims))
  return jnp.sum(values * weights, axis=(-3, -2, -1))


@lru_cache(maxsize=8)
def _coarse_grid(latitudes, longitudes, spacing):
  # Share the offline regridder's spherical cell boundaries. Here the weights
  # redistribute extensive cell mass, rather than averaging intensive fields.
  from graphcast.gcafs_prepare import _overlap_weights, _axis_bounds
  lat = np.asarray(latitudes)
  lon = np.asarray(longitudes) % 360
  target_lat = np.arange(-90+spacing/2, 90, spacing)
  target_lon = np.arange(spacing/2, 360, spacing)
  lat_width = lambda x: np.diff(np.sin(np.deg2rad(_axis_bounds(x, True))))
  lon_width = lambda x: np.diff(_axis_bounds(x))
  wlat = _overlap_weights(lat, target_lat, True)*lat_width(target_lat)[:,None]/lat_width(lat)[None,:]
  wlon = _overlap_weights(lon, target_lon)*lon_width(target_lon)[:,None]/lon_width(lon)[None,:]
  phi, lam = np.meshgrid(np.deg2rad(target_lat), np.deg2rad(target_lon), indexing='ij')
  phi, lam = phi.ravel(), lam.ravel()
  xyz = np.stack([np.cos(phi)*np.cos(lam), np.cos(phi)*np.sin(lam), np.sin(phi)], -1)
  # Great-circle separation, with exact zero on the diagonal.
  costs = np.arccos(np.clip(xyz @ xyz.T, -1, 1)).astype(np.float32)
  np.fill_diagonal(costs, 0)
  return wlat.astype(np.float32), wlon.astype(np.float32), costs


def _transport_cost(a, b, cost, epsilon, iterations):
  tiny = jnp.finfo(jnp.float32).tiny
  log_a, log_b = jnp.log(jnp.maximum(a, tiny)), jnp.log(jnp.maximum(b, tiny))
  kernel = -cost / epsilon
  def step(_, state):
    u, v = state
    u = log_a - logsumexp(kernel + v[None, :], axis=1)
    v = log_b - logsumexp(kernel + u[:, None], axis=0)
    return u, v
  u, v = jax.lax.fori_loop(0, iterations, step, (jnp.zeros_like(a), jnp.zeros_like(b)))
  log_plan = kernel + u[:, None] + v[None, :]
  plan = jnp.exp(log_plan)
  return jnp.sum(plan * (cost + epsilon * (log_plan - 1)))


def spatial_divergence(prediction, target, measure, mass_scale, config):
  """Shape comparison on nonnegative, physically weighted column mass."""
  dims = ("batch", "time", "hybrid", "lat", "lon")
  pred, truth = array(prediction.transpose(*dims)), array(target.transpose(*dims))
  def check_nonnegative(p, t):
    if np.any(np.asarray(p) < 0) or np.any(np.asarray(t) < 0):
      raise ValueError("Sinkhorn requires nonnegative concentrations")
  jax.debug.callback(check_nonnegative, jnp.min(pred), jnp.min(truth))
  weight = array(measure.broadcast_like(target).transpose(*dims))
  wlat, wlon, cost = _coarse_grid(tuple(target.lat.values), tuple(target.lon.values), config.sinkhorn_grid_degrees)
  def columns(x):
    x = jnp.sum(x * weight, axis=2).reshape((-1, len(target.lat), len(target.lon)))
    return jnp.einsum('iy,byx,jx->bij', jnp.asarray(wlat), x, jnp.asarray(wlon)).reshape((-1, cost.shape[0]))
  p, t = columns(pred), columns(truth)
  def one(pair):
    a, b = pair
    ma, mb = a.sum(), b.sum()
    active = (ma > mass_scale * config.empty_mass_fraction) & (mb > mass_scale * config.empty_mass_fraction)
    a = a / jnp.maximum(ma, 1e-30)
    b = b / jnp.maximum(mb, 1e-30)
    def evaluate(_):
      ot = lambda x, y: _transport_cost(x, y, jnp.asarray(cost), config.sinkhorn_epsilon, config.sinkhorn_iterations)
      return jnp.maximum(ot(a, b) - 0.5 * ot(a, a) - 0.5 * ot(b, b), 0)
    return jax.lax.cond(active, evaluate, lambda _: jnp.float32(0), operand=None)
  # Sequential map bounds memory rather than batching large transport matrices.
  return jax.lax.map(one, (p, t)).mean()


def objective(predictions, targets, geometry, field_scales, mass_scales,
              log_variances, config=LossConfig(), aerosol_units=None):
  """Three uncertainty-weighted tasks plus independently weighted mass error."""
  diagnostics, groups, mass_terms, spatial_terms = {}, [[], [], []], [], []
  for name in targets:
    pred, target = predictions[name], targets[name]
    scale = field_scales[name]
    error = array(((pred - target) / scale).transpose(*target.dims))
    lat = losses.normalized_latitude_weights(target)
    weight = array(lat.broadcast_like(target).transpose(*target.dims))
    group = 1 if name in gcafs.AEROSOLS else 2 if name == gcafs.AOD else 0
    if group == 1:
      ae = jnp.abs(error)
      pointwise = jnp.where(ae <= config.huber_delta, 0.5*error**2,
                           config.huber_delta*(ae-0.5*config.huber_delta))
      measure = mass_measure(target, geometry, (aerosol_units or {}).get(name))
      pm, tm = physical_mass(pred, measure), physical_mass(target, measure)
      ms = array(mass_scales[name])
      mass_terms.append(jnp.mean(jnp.abs(pm-tm) / ms))
      diagnostics[f"mass/{name}/predicted_kg"] = pm.mean()
      diagnostics[f"mass/{name}/target_kg"] = tm.mean()
      diagnostics[f"mass/{name}/scaled_error"] = mass_terms[-1]
      diagnostics[f"mass/{name}/relative_error"] = jnp.mean(jnp.abs(pm-tm) / jnp.maximum(jnp.abs(tm), ms*config.empty_mass_fraction))
      for index, lead in enumerate(target.time.values):
        hours = int(lead / np.timedelta64(1, 'h'))
        diagnostics[f"mass/{name}/lead_{hours}h_scaled_error"] = jnp.mean(jnp.abs(pm[:,index]-tm[:,index])/ms)
      diagnostics[f"negative/{name}"] = jnp.mean(array(pred) < 0)
      level_axis = target.dims.index("hybrid")
      level_errors = jnp.mean(pointwise*weight, axis=tuple(i for i in range(error.ndim) if i != level_axis))
      for i, level in enumerate(target.hybrid.values):
        diagnostics[f"concentration/{name}/level_{level}"] = level_errors[i]
      if config.sinkhorn_weight:
        spatial_terms.append(spatial_divergence(pred, target, measure, ms, config))
    else:
      pointwise = error**2
    term = jnp.mean(pointwise * weight)
    groups[group].append(term)
    diagnostics[f"field/{name}"] = term
  if not all(groups):
    raise ValueError("GCAFS requires weather, concentration, and AOD targets")
  task_losses = jnp.stack([jnp.mean(jnp.stack(g)) for g in groups])
  spatial = jnp.mean(jnp.stack(spatial_terms)) if spatial_terms else jnp.float32(0)
  task_losses = task_losses.at[1].add(config.sinkhorn_weight * spatial)
  # Smooth bounded parameterization avoids dead gradients beyond clipping bounds.
  bound = config.log_variance_bound
  log_vars = bound * jnp.tanh(log_variances / bound)
  mass_loss = jnp.mean(jnp.stack(mass_terms))
  total = jnp.sum(jnp.exp(-log_vars)*task_losses + log_vars) + config.mass_weight*mass_loss
  for i, name in enumerate(("weather", "concentration", "aod")):
    diagnostics[f"loss/{name}"] = task_losses[i]
    diagnostics[f"weight/{name}"] = jnp.exp(-log_vars[i])
  diagnostics.update({"loss/mass": mass_loss, "loss/sinkhorn": spatial, "loss/total": total})
  return total, diagnostics


def forecast_metrics(predictions, targets, inputs):
  """Physical-unit MSE by lead; persistence uses only the last input frame.

  Log MSE rather than averaging batch RMSE, so validation can aggregate exactly.
  """
  result = {}
  for name in targets:
    target = targets[name]
    prediction = predictions[name]
    persistence = inputs[name].isel(time=-1, drop=True)
    for index, lead in enumerate(target.time.values):
      hours = int(lead / np.timedelta64(1, 'h'))
      truth = target.isel(time=index, drop=True)
      weight = losses.normalized_latitude_weights(truth)
      for method, field in (('model', prediction.isel(time=index, drop=True)), ('persistence', persistence)):
        error = (field-truth)**2 * weight
        result[f'mse/{method}/{name}/lead_{hours}h'] = jnp.mean(array(error))
  # Surface-regime metrics expose whether conditioning helps over source regions.
  if 'land_sea_mask' in inputs:
    for regime, mask in (('land', inputs.land_sea_mask >= 0.5), ('ocean', inputs.land_sea_mask < 0.5)):
      for name in (*gcafs.AEROSOLS, gcafs.AOD):
        target = targets[name]
        weight = losses.normalized_latitude_weights(target)*mask
        weights = array(weight.broadcast_like(target).transpose(*target.dims))
        error = array((predictions[name]-target).transpose(*target.dims))**2
        result[f'mse/{regime}/{name}'] = jnp.sum(error*weights)/jnp.maximum(weights.sum(), 1e-30)
  return result
