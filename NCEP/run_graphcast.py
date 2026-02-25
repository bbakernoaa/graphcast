"""
Description: Script to call the graphcast model using gdas products
Author: Sadegh Sadeghi Tabas (sadegh.tabas@noaa.gov)
Revision history:
    -20231218: Sadegh Tabas, initial code
    -20240118: Sadegh Tabas, S3 bucket module to upload data, adding forecast length, Updating batch dataset to account for forecast length
    -20240125: Linlin Cui, added a capability to save output as grib2 format
    -20240205: Sadegh Tabas, made the code clearer, added 37 pressure level option, updated upload to s3
    -20240731: Sadegh Tabas, added grib2 file for F000
    -20240815: Sadegh Tabas, update the directory of fine tuned model parameters
    -20240911: Linlin Cui, temporarily disable deleting input file in this script and enable it in run_graphcast_exp.py script
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import os
import re
from typing import Any, Optional

import boto3
import haiku as hk
import jax
import numpy as np
import pandas as pd
import xarray as xr
from graphcast import (
    autoregressive,
    casting,
    checkpoint,
    data_utils,
    graphcast,
    normalization,
    rollout,
)


class GraphCastModel:
    """Wrapper class for running GraphCast predictions.

    This class handles loading the pre-trained model, preparing input data,
    running the model using JAX, and saving/uploading the results.
    """

    def __init__(
        self,
        pretrained_model_path: str,
        gdas_data_path: str,
        output_dir: Optional[str] = None,
        num_pressure_levels: int = 13,
        forecast_length: int = 40,
        method: str = "iris",
    ):
        """Initializes the GraphCastModel.

        Args:
            pretrained_model_path: Path to the pre-trained model weights and stats.
            gdas_data_path: Path to the input GDAS data in NetCDF format.
            output_dir: Directory to save the forecast outputs.
            num_pressure_levels: Number of pressure levels used by the model (13 or 37).
            forecast_length: Number of 6-hourly forecast steps to generate.
            method: Method for GRIB2 conversion ('iris' or 'grib2io').
        """
        self.pretrained_model_path = pretrained_model_path
        self.gdas_data_path = gdas_data_path
        self.forecast_length = forecast_length
        self.num_pressure_levels = num_pressure_levels
        self.method = method

        if output_dir is None:
            self.output_dir = os.path.join(
                os.getcwd(), f"forecasts_{str(self.num_pressure_levels)}_levels"
            )
        else:
            self.output_dir = os.path.join(
                output_dir, f"forecasts_{str(self.num_pressure_levels)}_levels"
            )
        os.makedirs(self.output_dir, exist_ok=True)

        self.params: Any = None
        self.state: dict = {}
        self.model_config: Any = None
        self.task_config: Any = None
        self.diffs_stddev_by_level: Optional[xr.Dataset] = None
        self.mean_by_level: Optional[xr.Dataset] = None
        self.stddev_by_level: Optional[xr.Dataset] = None
        self.current_batch: Optional[xr.Dataset] = None
        self.inputs: Optional[xr.Dataset] = None
        self.targets: Optional[xr.Dataset] = None
        self.forcings: Optional[xr.Dataset] = None
        self.s3_bucket_name = "noaa-nws-graphcastgfs-pds"
        self.dates: Optional[pd.DatetimeIndex] = None
        self.model: Any = None

    def load_pretrained_model(self):
        """Loads pre-trained GraphCast model weights and configuration."""
        if self.num_pressure_levels == 13:
            model_weights_path = (
                f"{self.pretrained_model_path}/params/GCGFSv2_finetuned - GDAS - ERA5"
                " - resolution 0.25 - pressure levels 13 - mesh 2to6 - precipitation"
                " output only.npz"
            )
        else:
            model_weights_path = (
                f"{self.pretrained_model_path}/params/GraphCast - ERA5 1979-2017"
                " - resolution 0.25 - pressure levels 37 - mesh 2to6 - precipitation"
                " input and output.npz"
            )

        with open(model_weights_path, "rb") as f:
            ckpt = checkpoint.load(f, graphcast.CheckPoint)
            self.params = ckpt.params
            self.state = {}
            self.model_config = ckpt.model_config
            self.task_config = ckpt.task_config

    def load_gdas_data(self):
        """Loads and prepares GDAS data for GraphCast."""
        self.current_batch = xr.load_dataset(self.gdas_data_path).compute()
        # Shape: [batch, time, lat, lon, level] for 3D variables
        # Shape: [batch, time, lat, lon] for 2D variables
        self.dates = pd.to_datetime(self.current_batch.datetime.values)

        if (self.forecast_length + 2) > len(self.current_batch["time"]):
            print("Updating batch dataset to account for forecast length")

            diff = int(self.forecast_length + 2 - len(self.current_batch["time"]))
            ds = self.current_batch

            # time and datetime update
            curr_time_range = ds["time"].values.astype("timedelta64[ns]")
            new_time_range = (
                np.arange(len(curr_time_range) + diff) * np.timedelta64(6, "h")
            ).astype("timedelta64[ns]")
            ds = ds.reindex(time=new_time_range)
            curr_datetime_range = ds["datetime"][0].values.astype("datetime64[ns]")
            new_datetime_range = curr_datetime_range[0] + np.arange(
                len(curr_time_range) + diff
            ) * np.timedelta64(6, "h")
            ds["datetime"][0] = new_datetime_range

            self.current_batch = ds
            print("batch dataset updated")

    def extract_inputs_targets_forcings(self):
        """Extracts inputs, targets, and forcings from the loaded data."""
        self.inputs, self.targets, self.forcings = (
            data_utils.extract_inputs_targets_forcings(
                self.current_batch,
                target_lead_times=slice("6h", f"{self.forecast_length * 6}h"),
                **dataclasses.asdict(self.task_config),
            )
        )

    def load_normalization_stats(self):
        """Loads normalization statistics (mean and stddev)."""
        diffs_stddev_path = (
            f"{self.pretrained_model_path}/stats/diffs_stddev_by_level.nc"
        )
        mean_path = f"{self.pretrained_model_path}/stats/mean_by_level.nc"
        stddev_path = f"{self.pretrained_model_path}/stats/stddev_by_level.nc"

        with open(diffs_stddev_path, "rb") as f:
            self.diffs_stddev_by_level = xr.load_dataset(f).compute()
        with open(mean_path, "rb") as f:
            self.mean_by_level = xr.load_dataset(f).compute()
        with open(stddev_path, "rb") as f:
            self.stddev_by_level = xr.load_dataset(f).compute()

    def _with_configs(self, fn):
        """Wraps a function with model and task configurations."""
        return functools.partial(
            fn,
            model_config=self.model_config,
            task_config=self.task_config,
        )

    def _with_params(self, fn):
        """Wraps a function with model parameters and state."""
        return functools.partial(fn, params=self.params, state=self.state)

    @staticmethod
    def _drop_state(fn):
        """Drops the state from the output of a function."""
        return lambda **kw: fn(**kw)[0]

    def load_model(self):
        """Constructs and JIT-compiles the GraphCast model."""

        def construct_wrapped_graphcast(model_config, task_config):
            """Constructs and wraps the GraphCast Predictor."""
            predictor = graphcast.GraphCast(model_config, task_config)
            predictor = casting.Bfloat16Cast(predictor)
            predictor = normalization.InputsAndResiduals(
                predictor,
                diffs_stddev_by_level=self.diffs_stddev_by_level,
                mean_by_level=self.mean_by_level,
                stddev_by_level=self.stddev_by_level,
            )
            predictor = autoregressive.Predictor(
                predictor,
                gradient_checkpointing=True,
            )
            return predictor

        @hk.transform_with_state
        def run_forward(
            model_config,
            task_config,
            inputs: xr.Dataset,
            targets_template: xr.Dataset,
            forcings: xr.Dataset,
        ):
            """Forward pass of the GraphCast model.

            Args:
                model_config: Model configuration.
                task_config: Task configuration.
                inputs: Input dataset. Shapes typically [batch=1, time=2, lat=721, lon=1440, level=13/37].
                targets_template: Template for target dataset. Shapes typically [batch=1, time=N, lat=721, lon=1440, level=13/37].
                forcings: Forcings dataset. Shapes typically [batch=1, time=N+2, lat=721, lon=1440, level=13/37].

            Returns:
                The predicted trajectory.
            """
            predictor = construct_wrapped_graphcast(model_config, task_config)
            return predictor(
                inputs, targets_template=targets_template, forcings=forcings
            )

        jax.jit(self._with_configs(run_forward.init))
        self.model = self._drop_state(
            self._with_params(jax.jit(self._with_configs(run_forward.apply)))
        )

    def get_predictions(self):
        """Runs GraphCast and generates forecasts.

        Returns:
            xarray.Dataset: The generated forecasts.
        """
        print(
            f"Start running GraphCast for {self.forecast_length} steps "
            f"--> {self.forecast_length * 6} hours."
        )
        self.load_model()

        forecasts = rollout.chunked_prediction(
            self.model,
            rng=jax.random.PRNGKey(0),
            inputs=self.inputs,
            targets_template=self.targets * np.nan,
            forcings=self.forcings,
        )

        self.save_grib2(forecasts)
        return forecasts

    def save_grib2(self, forecasts: xr.Dataset):
        """Saves forecasts in GRIB2 format.

        Args:
            forecasts: The forecast dataset to save.
        """
        # Call and save f000 in grib2
        ds = self.current_batch
        ds = ds.drop_vars(
            ["geopotential_at_surface", "land_sea_mask", "total_precipitation_6hr"]
        )
        for var in ds.data_vars:
            if "long_name" in ds[var].attrs:
                del ds[var].attrs["long_name"]
        ds = ds.isel(time=slice(1, 2))
        ds["time"] = ds["time"] - pd.Timedelta(hours=6)

        if self.method == "iris":
            from utils.nc2grib import Netcdf2Grib

            converter = Netcdf2Grib()
            converter.save_grib2(self.dates, ds, self.output_dir)
            converter.save_grib2(self.dates, forecasts, self.output_dir)

        elif self.method == "grib2io":
            from utils.grib2io import Netcdf2Grib

            converter = Netcdf2Grib(self.dates[0][1])
            converter.save_grib2(ds, self.output_dir)
            converter.save_grib2(forecasts, self.output_dir)
        else:
            raise ValueError(f"method {self.method} is not supported!")

    def upload_to_s3(self, keep_data: bool):
        """Uploads input and forecast data to S3 bucket.

        Args:
            keep_data: Whether to keep local files after uploading.
        """
        s3 = boto3.client("s3")

        # Extract date and time information from the input file name
        input_file_name = os.path.basename(self.gdas_data_path)
        date_match = re.search(r"date-(\d{8})(\d{2})", input_file_name)

        if date_match:
            date = date_match.group(1)
            time = date_match.group(2)
        else:
            print("Could not extract date and time from filename.")
            return

        # Define S3 key paths for input and output files
        input_s3_key = f"graphcastgfs.{date}/{time}/input/{input_file_name}"
        s3.upload_file(self.gdas_data_path, self.s3_bucket_name, input_s3_key)

        # Upload output files to S3
        s3_prefix = (
            f"graphcastgfs.{date}/{time}/forecasts_{self.num_pressure_levels}_levels"
        )

        for root, _, files in os.walk(self.output_dir):
            for file in files:
                local_path = os.path.join(root, file)
                relative_path = os.path.relpath(local_path, self.output_dir)
                s3_path = os.path.join(s3_prefix, relative_path)
                s3.upload_file(local_path, self.s3_bucket_name, s3_path)

        print("Upload to s3 bucket completed.")

        if not keep_data:
            print("Removing input and forecast data from the local directory...")
            try:
                import shutil

                shutil.rmtree(self.output_dir)
            except Exception as e:
                print(f"Error removing local files: {str(e)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run GraphCast model.")
    parser.add_argument(
        "-i", "--input", help="input file path (including file name)", required=True
    )
    parser.add_argument(
        "-w",
        "--weights",
        help="parent directory of the graphcast params and stats",
        required=True,
    )
    parser.add_argument(
        "-l",
        "--length",
        help="length of forecast (6-hourly), an integer number in range [1, 40]",
        required=True,
    )
    parser.add_argument("-o", "--output", help="output directory", default=None)
    parser.add_argument(
        "-p", "--pressure", help="number of pressure levels", default=13
    )
    parser.add_argument(
        "-m",
        "--method",
        help="using either grib2io or iris to convert nc to grib2",
        default="iris",
    )
    parser.add_argument(
        "-u",
        "--upload",
        help="upload input data as well as forecasts to noaa s3 bucket (yes or no)",
        default="no",
    )
    parser.add_argument(
        "-k",
        "--keep",
        help="keep input and output after uploading to noaa s3 bucket (yes or no)",
        default="no",
    )

    args = parser.parse_args()
    runner = GraphCastModel(
        args.weights,
        args.input,
        args.output,
        int(args.pressure),
        int(args.length),
        args.method,
    )

    runner.load_pretrained_model()
    runner.load_gdas_data()
    runner.extract_inputs_targets_forcings()
    runner.load_normalization_stats()
    runner.get_predictions()

    upload_data_to_s3 = args.upload.lower() == "yes"
    keep_local_data = args.keep.lower() == "yes"

    if upload_data_to_s3:
        runner.upload_to_s3(keep_local_data)
