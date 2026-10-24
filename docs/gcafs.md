# GCAFS training

This implementation predicts GEFS chemistry concentrations, near-550-nm total
AOD, and weather jointly. Soil moisture, soil temperature, snow, precipitation,
boundary-layer height, vegetation seasonality, land cover, population, and dust
erodibility condition the aerosol forecast. Explicit emissions and source/sink
budget closure remain deferred. No production training has been performed.

## Install and run

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-gcafs.txt
.venv/bin/python -m pytest graphcast/gcafs_test.py graphcast/data_utils_test.py graphcast/checkpoint_test.py
.venv/bin/python train_gcafs.py --config docs/gcafs_train.yaml
```

Edit the example's data path, ancillary class/layer counts, date split, and output
path first. It starts a fresh model; weather checkpoint weights cannot simply be
loaded into the expanded encoder/decoder. Adjust architecture and rollout length
for the training hardware. Replace the CPU JAX wheel with a compatible GPU build
on a GPU cluster. GRIB preparation uses `grib2io` and NCEPLIBS-g2c; install those
through the site's modules or conda-forge first, or point `G2C_DIR` to a local
g2c installation before installing requirements. A source build needs a C compiler.
If NCEPLIBS-ip is unavailable, install grib2io with
`--config-settings=cmake.define.GRIB2IO_WITH_IP=OFF`; this pipeline supplies its
own conservative horizontal regridding and does not use grib2io interpolation.
Optional MPI training requires `mpi4py` and `mpi: true`; gradients
and learned loss parameters are averaged across ranks with host collectives. Each
rank selects its local device via the launcher, and saves a rank-specific resume
checkpoint including its sampler RNG. Distributed model state is currently empty
(GraphCast uses layer normalization); do not introduce running-statistic layers
without synchronizing that state too.

The trainer validates required inputs, splits by initialization date, computes
normalization exclusively on the training split, and saves model/optimizer state,
learned loss weights, normalization, configuration, ancillary versions, and RNG.
`resume: true` rejects incompatible metadata. Checkpoints are trusted pickle files;
do not load checkpoints from untrusted sources. Data content is expected to be
immutable under its recorded source and ancillary version.

## Prepared dataset contract

One Zarr dataset has `init` (UTC datetime) and `lead` (timedelta) dimensions.
Leads are contiguous at three-hour intervals; at least two history frames and
one future frame are needed. Samples never concatenate different initializations.
Using forecast lead sequences provides emulator supervision, not an independent
analysis-based verification dataset.

All horizontal fields use a global regular 0.5° latitude/longitude grid, ascending
latitude and longitude in [0,360). The preparer uses pole-centered latitudes.
Every field has explicit `units`. Dataset attributes `source`, `ancillary_version`,
and `ancillary_provenance` document the data and map sources. Missing values fail
validation. No synthetic zeros substitute for unavailable drivers.

| Fields | Additional dimensions | Role |
| --- | --- | --- |
| `dust_1`–`dust_5`, `sea_salt_1`–`sea_salt_5`, `sulfate`, hydrophobic/hydrophilic organic and black carbon | `hybrid` (20 model layers) | Inputs and targets; native layers are conservatively merged |
| `total_aod_550nm` | none | Input and target; total aerosol AOTK band 545–565 nm |
| temperature, geopotential, u/v winds, vertical velocity, specific humidity | `level` (hPa) | Inputs and targets |
| 2 m temperature/specific humidity, surface pressure, 10 m u/v winds | none | Inputs and targets |
| `soil_moisture`, `soil_temperature` | `soil_layer` | Control-member forcings |
| `snow_cover`, `boundary_layer_height`, `total_precipitation_3hr`, `leaf_area_index` | none | Control/seasonal forcings |
| `land_cover_fraction` | `land_class` | Static category fractions summing to one |
| `population_density`, `dust_erodibility`, `vegetation_cover`, `geopotential_at_surface`, `land_sea_mask` | none | Static maps; no forecast axes |
| `layer_air_mass` and/or `cell_volume` | `hybrid`, optional `init`/`lead` | Loss-only geometry, including physical cell area |

Time-varying fields also carry `init,lead,lat,lon`; static maps carry `lat,lon`.
Canonical names are defined in `graphcast/gcafs.py`. Generated calendar forcings
are derived from valid time and longitude. The default pressure levels are
50,100,150,200,250,300,400,500,600,700,850,925,1000 hPa. Retain soil-layer depth
labels in `soil_layer` and document source units and depths in ancillary metadata.
No aerosol vertical remapping onto pressure levels is performed.

## Preparing GRIB inputs

Use chemistry `chem/pgrb2ap5` for the 3D fields, adjacent `chem/pgrb2ap25` for AOD,
and atmospheric `gec00` products from both `atmos/pgrb2ap5` and `atmos/pgrb2bp5`.
Supply local GRIB files and a JSON manifest; data downloading is separate.

```bash
.venv/bin/python -m graphcast.gcafs_prepare --inventory /path/to/chem.grib2
.venv/bin/python -m graphcast.gcafs_prepare --chemistry-template '/data/{date}/{hour}' > chemistry-fields.json
.venv/bin/python -m graphcast.gcafs_prepare --manifest manifest.json --output /path/to/gcafs.zarr
```

The inventory prints native grib2io species, size, wavelength, surface, lead and unit attributes.
`--chemistry-template` emits all 15 concentration selectors and the total AOD
selector, verified against the linked 2026-10-23 archive. Merge this dictionary
into the manifest's `fields`, then add meteorology, surface fields, and geometry.
The verified concentrations are in micrograms/m3, so they require cell volumes.
grib2io recognizes the AOD field as `totAOD550` with source units `Numeric`;
the generated selector also specifies its numeric parameter identity and
aerosol/wavelength metadata, with canonical dimensionless output units.
Each manifest field has an exact `filter`, `path` template, `source_units`, output
`units`, optional `scale` and `offset`, and optional vertical `dimension` and
`level_key` (default `valueOfFirstFixedSurface`). Filters use native grib2io
attribute names; GRIB table descriptors are compared by their numeric values.
Isobaric surface values are converted from Pa to the task's hPa coordinate.
Inventory `refDate` is ISO UTC, and `leadTime`/`duration` are in hours.
Paths accept `{date}`, `{hour}`, and `{lead:03d}`.
Filters must distinguish species and size bins; AOD filters must select total
aerosol and the 545–565 nm band. Multiple matches at the same level are rejected.
Do not use PMTF/PMTC short names alone to identify species. Dust and sea-salt bins
are numbered in increasing archived particle size. Preserve hydrophilic and
hydrophobic carbon separately.

Minimal manifest structure (add **all** fields required by the contract):

```json
{
  "task": {"land_cover_classes": 17, "soil_layers": 4},
  "initializations": ["2024-01-01T00:00:00"],
  "leads_hours": [0, 3, 6, 9, 12],
  "ancillary": "/path/to/ancillary.nc",
  "fields": {
    "surface_pressure": {
      "path": "/data/{date}/{hour}/gec00.t{hour}z.pgrb2a.0p50.f{lead:03d}",
      "filter": {"discipline": 0, "parameterCategory": 3, "parameterNumber": 0, "typeOfFirstFixedSurface": 1},
      "source_units": "Pa", "units": "Pa"
    }
  }
}
```

For precipitation select the preceding three-hour interval using the GRIB step
metadata. At lead 0, the sampler uses the known zero accumulation at initialization;
later leads require a three-hour accumulated interval. Convert cumulative
accumulations to interval amounts upstream if the archive does not supply that
interval directly; never relabel cumulative totals.
A field's `path` may also be a list of templates to combine pressure levels from
the atmospheric A and B products. Duplicate levels are rejected; the configured
pressure levels are selected before fields are merged.
Inspect decoded units before choosing a conversion: geopotential height needs
conversion to geopotential, and aerosol GRIB units must be verified rather than
inferred from a variable name. The preparer validates initialization and lead.

The ancillary NetCDF contains the static maps, monthly `leaf_area_index` indexed
by `month=1..12`, and optionally `hybrid_a` [Pa] / `hybrid_b` [1] on `interface`.
For 64 native aerosol levels, provide 65 interface entries with interface
coordinates `0..64`; differencing then labels layers `1..64` in the same order as
the GRIB hybrid levels. Set `task.hybrid_levels: 20` to merge adjacent native
layers into 20 groups. Concentrations are averaged using layer air mass or cell
volume, while geometry is summed over each group to preserve column burden. The
64 native interfaces remain required to construct geometry before merging.
Reversed or unlabeled interfaces fail validation rather than being silently
assigned to aerosol layers.
Hybrid layer air mass is `area*abs(diff(A+B*surface_pressure))/g`.
For mass concentration, additionally supply air density on those same hybrid
levels or supply `cell_volume` directly. Pressure-level density is not a substitute
without a documented vertical interpolation. Chemistry geometry must match the
chemistry vertical coordinate, not an assumed control-member hybrid grid.

The preparer performs spherical conservative area averaging for AOD, map fractions,
and other horizontal fields, selects vegetation by valid month, and writes cycle-
indexed Zarr. Population input is density, not per-pixel population counts. Maps
are user-supplied and must include provenance and versions; no ancillary product
is silently selected. Preserve valid desert/ocean zeros.

## Objective and evaluation

Weather and AOD use scaled latitude-weighted MSE. Concentrations use scaled Huber
error, averaged equally across species and hybrid levels. Aerosol and AOD model
inputs are represented as `log1p(value / reference_scale)` before normalization;
the reference scale is the training mean for each species and hybrid level (AOD
has one global reference). Means, standard deviations, and residual scales are
fit on the training split only. Weather fields remain in their original linear
space. Predictions are decoded before physical-space losses are evaluated.
Global aerosol burden is integrated in physical units: mixing ratio [kg/kg]
times layer air mass [kg], or concentration [kg/m3] times cell volume [m3].
Micrograms/m3 are explicitly converted to kg/m3.

At every lead, the mass term is the species-average absolute burden mismatch,
divided by each species' training mean absolute burden (minimum `mass_floor_kg`).
It is **target-burden matching, not exact temporal conservation**: sources,
deposition, and chemistry can change the GEFS target mass. In transformed space,
a scaled softplus constrains aerosol and AOD predictions to nonnegative log
values before the inverse transform. Its transition width is 1% of each field's
training log-space standard deviation, retaining gradients near zero. This
keeps decoded values nonnegative before they enter the loss or autoregressive
feedback. Dataset validation rejects negative observed aerosol or AOD values
instead of silently changing training targets. Positivity does not replace the
separate burden-matching loss or guarantee exact conservation.

Three learned bounded log variances balance weather, concentration, and AOD:
`sum(exp(-s)*L+s) + mass_weight*Lmass`. Their initial values are zero. The mass term
is independently weighted and cannot be disabled by learned uncertainty. AOD is
supervised directly; no physical concentration-to-AOD operator is assumed.

Optional Sinkhorn (`sinkhorn_weight > 0`) compares normalized physical column
mass on 5° cells using great-circle angular distances. It is an entropically
regularized, debiased transport loss, not exact EMD. It rejects negative fields,
skips effectively empty distributions, and handles mass magnitude through the
separate mass term. Its dense cost matrix has up to 2592² entries; benchmark
production memory and gradients before enabling it. Default epsilon is 0.05
radians, 50 iterations; weight is zero by default.

JSON diagnostics include unweighted tasks, learned weights, species/level errors,
burden errors, negative concentrations, and physical MSE by lead versus persistence.
Take square roots of aggregated MSE to report RMSE. Land/ocean metrics provide a
surface-regime comparison. Run fresh paired experiments with
`task.surface_conditioning: false` and `loss.mass_weight: 0` for ablations.
Full-size skill, emissions attribution, and physical deposition performance must
be evaluated on real data; synthetic smoke tests establish software behavior.
