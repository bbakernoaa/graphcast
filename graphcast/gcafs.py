"""GCAFS task contract. Aerosol names identify species AND size bins."""
import dataclasses

from graphcast import graphcast as gc

AEROSOLS = tuple(
    [f"dust_{i}" for i in range(1, 6)]
    + [f"sea_salt_{i}" for i in range(1, 6)]
    + ["sulfate", "organic_carbon_hydrophobic", "organic_carbon_hydrophilic",
       "black_carbon_hydrophobic", "black_carbon_hydrophilic"])
AOD = "total_aod_550nm"
STATIC = ("geopotential_at_surface", "land_sea_mask", "population_density",
          "dust_erodibility", "vegetation_cover")
SEASONAL = ("leaf_area_index",)
SURFACE_FORCINGS = ("soil_moisture", "soil_temperature", "snow_cover",
                    "boundary_layer_height", "total_precipitation_3hr")
WEATHER_3D = ("temperature", "geopotential", "u_component_of_wind",
              "v_component_of_wind", "vertical_velocity", "specific_humidity")
WEATHER_2D = ("2m_temperature", "2m_specific_humidity", "surface_pressure",
              "10m_u_component_of_wind", "10m_v_component_of_wind")
WEATHER = WEATHER_3D + WEATHER_2D


def make_task(land_cover_classes, soil_layers=4, hybrid_levels=64,
              pressure_levels=gc.PRESSURE_LEVELS_WEATHERBENCH_13,
              surface_conditioning=True):
  """Explicit sizes keep land categories and soil layers out of vertical axes."""
  if land_cover_classes < 1 or soil_layers < 1 or hybrid_levels < 1:
    raise ValueError("Dimension sizes must be positive")
  targets = WEATHER + AEROSOLS + (AOD,)
  forcings = ((SURFACE_FORCINGS + SEASONAL) if surface_conditioning else ()) + gc.GENERATED_FORCING_VARS
  static = STATIC + ("land_cover_fraction",) if surface_conditioning else gc.STATIC_VARS
  dims = tuple((name, ("level",) if name in WEATHER_3D else
                ("hybrid",)) for name in targets if name in WEATHER_3D + AEROSOLS)
  return gc.TaskConfig(
      input_variables=targets + forcings + static,
      target_variables=targets, forcing_variables=forcings,
      pressure_levels=tuple(pressure_levels), input_duration="6h",
      target_variable_dims=dims,
      extra_dim_sizes=(("hybrid", hybrid_levels),
                       ("soil_layer", soil_layers),
                       ("land_class", land_cover_classes)))


def static_variables(task):
  return tuple(n for n in task.input_variables
               if n not in task.target_variables and n not in task.forcing_variables)


def task_metadata(task):
  return dataclasses.asdict(task)
