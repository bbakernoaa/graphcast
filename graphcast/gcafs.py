"""Task definitions and variable groups for GCAFS aerosol forecasting.

The task schema separates meteorological pressure levels, aerosol hybrid
levels, soil layers, and land-cover classes. Aerosol variable names encode
both chemical species and particle-size bins where applicable.
"""
import dataclasses

from graphcast import graphcast as gc

AEROSOLS = tuple(
    [f"dust_{i}" for i in range(1, 6)]
    + [f"sea_salt_{i}" for i in range(1, 6)]
    + ["sulfate", "organic_carbon_hydrophobic", "organic_carbon_hydrophilic",
       "black_carbon_hydrophobic", "black_carbon_hydrophilic"])
AOD = "total_aod_550nm"
LOG_TRANSFORM_VARIABLES = AEROSOLS + (AOD,)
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


def make_task(land_cover_classes, soil_layers=4, hybrid_levels=20,
              pressure_levels=gc.PRESSURE_LEVELS_WEATHERBENCH_13,
              surface_conditioning=True):
  """Build the GraphCast task schema for a GCAFS forecasting experiment.

  Args:
    land_cover_classes: Number of land-cover categories represented by the
      ``land_cover_fraction`` input.
    soil_layers: Number of soil layers represented by soil moisture and soil
      temperature inputs. Defaults to 4.
    hybrid_levels: Number of aerosol model levels after any conservative
      vertical aggregation. Defaults to 20.
    pressure_levels: Pressure levels, in hPa, used by meteorological targets.
      Defaults to the 13-level WeatherBench pressure coordinate.
    surface_conditioning: Whether to include GCAFS surface and seasonal
      conditioning fields. If false, use the standard GraphCast static fields.

  Returns:
    A ``TaskConfig`` describing input variables, prediction targets, forcing
    variables, and explicit non-weather dimensions.

  Raises:
    ValueError: If any explicitly sized dimension is less than one.

  Notes:
    The explicit ``hybrid``, ``soil_layer``, and ``land_class`` sizes keep
    chemistry and surface categories separate from pressure-level axes.
  """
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
  """Return task inputs that do not vary over forecast time.

  Args:
    task: Task configuration whose inputs, targets, and forcings define the
      variable roles.

  Returns:
    A tuple of static input variable names.
  """
  return tuple(n for n in task.input_variables
               if n not in task.target_variables and n not in task.forcing_variables)


def task_metadata(task):
  """Convert a task configuration into a serialization-friendly dictionary.

  Args:
    task: Task configuration to serialize.

  Returns:
    The dataclass fields as a dictionary, including tuple-based dimension
    metadata.
  """
  return dataclasses.asdict(task)
