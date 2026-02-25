#!/usr/bin/env python

from __future__ import annotations

import datetime
import json
import os
import subprocess
from time import time
from typing import Optional

import grib2io
import numpy as np
import pandas as pd
import xarray as xr

SECTION3 = np.array(
    [
        0,
        1038240,
        0,
        0,
        0,
        6,
        0,
        0,
        0,
        0,
        0,
        0,
        1440,
        721,
        0,
        -1,
        90000000,
        0,
        48,
        -90000000,
        359750000,
        250000,
        250000,
        0,
    ]
)


class Netcdf2Grib:
    """Utility for converting NetCDF data to GRIB2 format using grib2io."""

    def __init__(self, start_date: datetime.datetime):
        """Initializes Netcdf2Grib.

        Args:
            start_date: Start date of the forecast.
        """
        with open("utils/tables.json", "r") as f:
            self.attrs = json.load(f)
        self.start_date = start_date

    def create_grib2_message(
        self, var: str, lead: int, level: Optional[float] = None
    ) -> grib2io.Grib2Message:
        """Creates a GRIB2 message for a variable.

        Args:
            var: Variable name.
            lead: Lead time in hours.
            level: Optional pressure level.

        Returns:
            The created GRIB2 message.
        """
        duration = datetime.timedelta(hours=0)
        if var == "total_precipitation_6hr":
            duration = datetime.timedelta(hours=6)
        elif var == "total_precipitation_cumsum":
            duration = datetime.timedelta(hours=lead)

        msg = grib2io.Grib2Message(
            section3=SECTION3,
            pdtn=self.attrs[var]["templates"]["pdtn"],
            drtn=self.attrs[var]["templates"]["drtn"],
        )

        for k, v in self.attrs[var]["attrs"].items():
            setattr(msg, k, v)

        msg.refDate = self.start_date
        msg.duration = duration
        msg.unitOfForecastTime = 1  # Hour
        msg.leadTime = datetime.timedelta(hours=lead)
        if level is not None:
            msg.scaledValueOfFirstFixedSurface = level

        return msg

    def save_grib2(self, xarray_ds: xr.Dataset, outdir: str):
        """Converts NetCDF dataset to GRIB2 format files.

        Args:
            xarray_ds: Input NetCDF dataset.
            outdir: Output directory to save GRIB2 files.
        """
        # Convert geopotential to geopotential height.
        xarray_ds["geopotential"] = xarray_ds["geopotential"] / 9.80665

        # Successively accumulate 6-hr precip.
        if "total_precipitation_6hr" in xarray_ds:
            xarray_ds["total_precipitation_6hr"] = (
                xarray_ds["total_precipitation_6hr"].clip(min=0) * 1000
            )
            xarray_ds["total_precipitation_cumsum"] = xarray_ds[
                "total_precipitation_6hr"
            ].cumsum(axis=0)

        # Convert levels values from mb to Pa.
        xarray_ds["level"] = xarray_ds["level"] * 100
        if "batch" in xarray_ds.dims:
            xarray_ds = xarray_ds.squeeze(dim="batch")

        # Reverse lat
        xarray_ds = xarray_ds.reindex(lat=xarray_ds.lat[::-1])

        for t_step in xarray_ds.coords["time"]:
            ds_singletime = xarray_ds.sel(time=t_step)

            cycle = self.start_date.hour
            lead = int(t_step.dt.total_seconds() // 3600)
            outfile = os.path.join(
                outdir, f"graphcastgfs.t{cycle:02d}z.pgrb2.0p25.f{lead:03d}"
            )

            if os.path.isfile(outfile):
                os.remove(outfile)

            grib2_out = grib2io.open(outfile, mode="w")
            print(f" Opening GRIB2 File: {outfile}")

            for var in sorted(xarray_ds.data_vars):
                da = ds_singletime[var]

                if "level" in da.coords:
                    for level in da.coords["level"]:
                        msg = self.create_grib2_message(var, lead, level=float(level))
                        msg.data = da.sel(level=level).values
                        msg.pack()
                        print(f"\t{msg}")
                        grib2_out.write(msg)
                else:
                    msg = self.create_grib2_message(var, lead)
                    msg.data = da.values
                    msg.pack()
                    print(f"\t{msg}")
                    grib2_out.write(msg)

            grib2_out.close()

            # Use wgrib2 to generate index files
            output_idx_file = f"{outfile}.idx"
            wgrib2_command = ["wgrib2", "-s", outfile]

            try:
                with open(output_idx_file, "w") as f_out:
                    subprocess.run(wgrib2_command, stdout=f_out, check=True)
                print(f"Index file created successfully: {output_idx_file}")
            except subprocess.CalledProcessError as e:
                print(f"Error running wgrib2 command: {e}")


if __name__ == "__main__":
    table_file = "tables.json"

    start_date = pd.to_datetime("2025-07-30 06:00:00")
    ds = xr.open_dataset("forecasts_levels-13_steps-64.nc")

    t0 = time()
    outdir = "./forecasts_levels-13"
    os.makedirs(outdir, exist_ok=True)
    # converter = Netcdf2Grib(table_file, start_date)
    converter = Netcdf2Grib(start_date)
    converter.save_grib2(ds, outdir)

    print(f"It took {(time() - t0) / 60} mins")
