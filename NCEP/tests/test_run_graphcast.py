from __future__ import annotations

import os
import numpy as np
import pytest
import xarray as xr
import pandas as pd
from NCEP.run_graphcast import GraphCastModel

def test_graphcast_model_init():
    runner = GraphCastModel(
        pretrained_model_path="/tmp/model",
        gdas_data_path="/tmp/data.nc",
        num_pressure_levels=13,
        forecast_length=4
    )
    assert runner.num_pressure_levels == 13
    assert runner.forecast_length == 4
    assert "forecasts_13_levels" in runner.output_dir

def test_load_gdas_data_logic(tmp_path):
    # Create a dummy GDAS file
    gdas_file = tmp_path / "gdas_test.nc"

    lat = np.linspace(-90, 90, 10)
    lon = np.linspace(0, 350, 10)
    level = np.array([500, 850, 1000])
    time = pd.date_range("2023-01-01", periods=2, freq="6h")

    ds = xr.Dataset(
        data_vars={
            "geopotential": (["batch", "time", "level", "lat", "lon"], np.random.rand(1, 2, 3, 10, 10)),
            "datetime": (["batch", "time"], np.array([time.values]))
        },
        coords={
            "lat": lat,
            "lon": lon,
            "level": level,
            "time": time - time[0],
            "batch": [0]
        }
    )
    ds.to_netcdf(gdas_file)

    runner = GraphCastModel(
        pretrained_model_path="/tmp/model",
        gdas_data_path=str(gdas_file),
        num_pressure_levels=13,
        forecast_length=10
    )

    runner.load_gdas_data()

    assert runner.current_batch is not None
    # Check if time was extended due to forecast_length
    assert len(runner.current_batch.time) == 12 # 10 + 2
    assert runner.dates is not None
