"""
Description
@uthor: Sadegh Sadeghi Tabas (sadegh.tabas@noaa.gov)
Revision history:
    -20231010: Sadegh Tabas, initial code
    -20231204: Sadegh Tabas, calculating toa incident solar radiation, parallelizing, updating units, and resolving memory issues
    -20240112: Sadegh Tabas, (i)removing Pysolar as tisr would be calc through GC, (ii) add NOMADS option for downloading data, (iii) add 37 pressure levels, (iv) configurations for hera
    -20240124: Linlin Cui, added pygrib method to extract variables from grib2 files
    -20240205: Sadegh Tabas, add 37 pressure levels, update s3 bucket
    -20240214: Linlin Cui, update pygrib method to account for 37 pressure levels
    -20240221: Sadegh Tabas, (i) updated acc precip variable IC, (ii) initialize s3 credentials for cloud machines, (iii) updated wgrib2 process, pygrib process, s3 and nomads functions
    -20240425: Sadegh Tabas, (i) update s3 bucket resource,
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import subprocess
from datetime import datetime, timedelta
from typing import Optional

import boto3
import numpy as np
import pygrib
import requests
import xarray as xr
from botocore import UNSIGNED
from botocore.config import Config
from bs4 import BeautifulSoup


class GFSDataProcessor:
    """Processor for Global Data Assimilation System (GDAS) data.

    This class handles downloading GDAS data from NOAA S3 or NOMADS and
    processing it into a format suitable for GraphCast.
    """

    def __init__(
        self,
        start_datetime: datetime,
        end_datetime: datetime,
        num_pressure_levels: int = 13,
        download_source: str = "nomads",
        output_directory: Optional[str] = None,
        download_directory: Optional[str] = None,
        keep_downloaded_data: bool = True,
    ):
        """Initializes the GFSDataProcessor.

        Args:
            start_datetime: Start datetime for data processing.
            end_datetime: End datetime for data processing.
            num_pressure_levels: Number of pressure levels (13 or 37).
            download_source: Source for downloading data ('s3' or 'nomads').
            output_directory: Directory to save processed NetCDF files.
            download_directory: Directory to save downloaded GRIB2 files.
            keep_downloaded_data: Whether to keep downloaded files after processing.
        """
        self.start_datetime = start_datetime
        self.end_datetime = end_datetime
        self.num_levels = num_pressure_levels
        self.download_source = download_source
        self.output_directory = output_directory
        self.download_directory = download_directory
        self.keep_downloaded_data = keep_downloaded_data

        if self.download_source == "s3":
            self.s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))

        # Specify the S3 bucket name and root directory
        self.bucket_name = "noaa-gfs-bdp-pds"
        self.root_directory = "gdas"

        # Specify the local directory where you want to save the files
        if self.download_directory is None:
            self.local_base_directory = os.path.join(
                os.getcwd(), f"{self.bucket_name}_{self.num_levels}"
            )
        else:
            self.local_base_directory = os.path.join(
                self.download_directory, f"{self.bucket_name}_{self.num_levels}"
            )

        # List of file formats to download
        if self.num_levels == 13:
            self.file_formats = ["pgrb2.0p25.f000", "pgrb2.0p25.f006"]
        else:
            self.file_formats = [
                "pgrb2.0p25.f000",
                "pgrb2b.0p25.f000",
                "pgrb2.0p25.f006",
            ]

    def _get_s3_data(self, s3_prefix: str, file_format: str, local_directory: str):
        """Downloads data from S3 bucket.

        Args:
            s3_prefix: S3 prefix for the directory.
            file_format: File format to download.
            local_directory: Local directory to save the file.
        """
        s3_objects = self.s3.list_objects_v2(Bucket=self.bucket_name, Prefix=s3_prefix)
        for obj in s3_objects.get("Contents", []):
            obj_key = obj["Key"]
            if obj_key.endswith(f".{file_format}"):
                local_file_path = os.path.join(
                    local_directory, os.path.basename(obj_key)
                )
                self.s3.download_file(self.bucket_name, obj_key, local_file_path)
                print(f"Downloaded {obj_key} to {local_file_path}")

    def s3bucket(self, date_str: str, time_str: str, local_directory: str):
        """Orchestrates downloading from S3 for a specific date and time.

        Args:
            date_str: Date string (YYYYMMDD).
            time_str: Time string (HH).
            local_directory: Local directory to save files.
        """
        s3_prefix = f"{self.root_directory}.{date_str}/{time_str}/"

        datetime_obj = datetime.strptime(date_str + time_str, "%Y%m%d%H")
        datetime_before = datetime_obj - timedelta(hours=6)
        date_str_precip = datetime_before.strftime("%Y%m%d")
        time_str_precip = datetime_before.strftime("%H")
        s3_prefix_precip = f"{self.root_directory}.{date_str_precip}/{time_str_precip}/"

        for file_format in self.file_formats:
            if file_format != "pgrb2.0p25.f006":
                self._get_s3_data(s3_prefix, file_format, local_directory)
            else:
                self._get_s3_data(s3_prefix_precip, file_format, local_directory)

    def _get_nomads_data(
        self, date_str: str, time_str: str, file_format: str, local_directory: str
    ):
        """Downloads data from NOMADS.

        Args:
            date_str: Date string (YYYYMMDD).
            time_str: Time string (HH).
            file_format: File format to download.
            local_directory: Local directory to save files.
        """
        gdas_url = f"https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod/{self.root_directory}.{date_str}/{time_str}/atmos/"
        response = requests.get(gdas_url)
        if response.status_code == 200:
            soup = BeautifulSoup(response.content, "html.parser")
            anchor_tags = soup.find_all("a")
            file_urls = [
                gdas_url + tag["href"] for tag in anchor_tags if tag.get("href")
            ]

            for file_url in file_urls:
                if file_url.endswith(f".{file_format}"):
                    local_file_path = os.path.join(
                        local_directory, os.path.basename(file_url)
                    )
                    try:
                        subprocess.run(
                            ["wget", file_url, "-O", local_file_path], check=True
                        )
                        print(f"Download completed: {file_url} => {local_file_path}")
                    except subprocess.CalledProcessError as e:
                        print(f"Error downloading {file_url}: {e}")

    def nomads(self, date_str: str, time_str: str, local_directory: str):
        """Orchestrates downloading from NOMADS for a specific date and time.

        Args:
            date_str: Date string (YYYYMMDD).
            time_str: Time string (HH).
            local_directory: Local directory to save files.
        """
        datetime_obj = datetime.strptime(date_str + time_str, "%Y%m%d%H")
        datetime_before = datetime_obj - timedelta(hours=6)
        date_str_precip = datetime_before.strftime("%Y%m%d")
        time_str_precip = datetime_before.strftime("%H")

        for file_format in self.file_formats:
            if file_format != "pgrb2.0p25.f006":
                self._get_nomads_data(date_str, time_str, file_format, local_directory)
            else:
                self._get_nomads_data(
                    date_str_precip, time_str_precip, file_format, local_directory
                )

    def download_data(self):
        """Downloads GDAS data for the specified date range."""
        current_datetime = self.start_datetime
        while current_datetime <= self.end_datetime:
            date_str = current_datetime.strftime("%Y%m%d")
            time_str = current_datetime.strftime("%H")
            local_directory = os.path.join(
                self.local_base_directory, date_str, time_str
            )
            os.makedirs(local_directory, exist_ok=True)

            if self.download_source == "s3":
                self.s3bucket(date_str, time_str, local_directory)
            else:
                self.nomads(date_str, time_str, local_directory)

            current_datetime += timedelta(hours=6)
        print("Download completed.")

    def process_data_with_wgrib2(self):
        """Processes downloaded GRIB2 files using wgrib2 command line tool."""
        # Define the directory where your GRIB2 files are located
        data_directory = self.local_base_directory

        # Create a dictionary to specify the variables, levels,
        # and whether to extract only the first time step (if needed)
        variables_to_extract = {
            ".pgrb2.0p25.f000": {
                ":HGT:": {
                    "levels": [":surface:"],
                    "first_time_step_only": True,  # Extract only the first time step
                },
                ":TMP:": {
                    "levels": [":2 m above ground:"],
                },
                ":PRMSL:": {
                    "levels": [":mean sea level:"],
                },
                ":VGRD|UGRD:": {
                    "levels": [":10 m above ground:"],
                },
                ":SPFH|VVEL|VGRD|UGRD|HGT|TMP:": {
                    "levels": [
                        ":(50|100|150|200|250|300|400|500|600|700|850|925|1000) mb:"
                    ],
                },
            },
            ".pgrb2.0p25.f006": {
                ":LAND:": {
                    "levels": [":surface:"],
                    "first_time_step_only": True,  # Extract only the first time step
                },
                "^(597):": {  # APCP
                    "levels": [":surface:"],
                },
            },
        }
        if self.num_levels == 37:
            variables_to_extract[".pgrb2.0p25.f000"][":SPFH|VVEL|VGRD|UGRD|HGT|TMP:"][
                "levels"
            ] = [
                ":(1|2|3|5|7|10|20|30|50|70|100|150|200|250|300|350|400|450|500|550|600|650|700|750|800|850|900|925|950|975|1000) mb:"
            ]
            variables_to_extract[".pgrb2b.0p25.f000"] = {
                ":SPFH|VVEL|VGRD|UGRD|HGT|TMP:": {
                    "levels": [":(125|175|225|775|825|875) mb:"]
                }
            }

        # Create an empty list to store the extracted datasets
        extracted_datasets = []
        files = []
        print("Start extracting variables and associated levels from grib2 files:")
        # Loop through each folder (e.g., gdas.yyyymmdd)
        date_folders = sorted(next(os.walk(data_directory))[1])
        for date_folder in date_folders:
            date_folder_path = os.path.join(data_directory, date_folder)

            # Loop through each hour (e.g., '00', '06', '12', '18')
            for hour in ["00", "06", "12", "18"]:
                subfolder_path = os.path.join(date_folder_path, hour)

                # Check if the subfolder exists before processing
                if os.path.exists(subfolder_path):
                    # Loop through each GRIB2 file (.f000, .f001, .f006)
                    for file_extension, variable_data in variables_to_extract.items():
                        for variable, data in variable_data.items():
                            levels = data["levels"]
                            first_time_step_only = data.get(
                                "first_time_step_only", False
                            )

                            pattern = os.path.join(
                                subfolder_path, f"gdas.t*z{file_extension}"
                            )
                            # Use glob to search for files matching the pattern
                            matching_files = glob.glob(pattern)

                            # Check if there's exactly one matching file
                            if len(matching_files) == 1:
                                grib2_file = matching_files[0]
                                print("Found file:", grib2_file)
                            else:
                                print("Error: Found multiple or no matching files.")

                            # Extract the specified variables with levels from GRIB2
                            for level in levels:
                                output_file = f"{variable}_{level}_{date_folder}_{hour}{file_extension}_{self.num_levels}.nc"
                                files.append(output_file)

                                matches = re.findall(r"\d+", level)
                                curr_levels = [int(match) for match in matches]
                                number_of_levels = len(curr_levels)

                                wgrib2_command = [
                                    "wgrib2",
                                    "-nc_nlev",
                                    f"{number_of_levels}",
                                    grib2_file,
                                    "-match",
                                    f"{variable}",
                                    "-match",
                                    f"{level}",
                                    "-netcdf",
                                    output_file,
                                ]
                                subprocess.run(wgrib2_command, check=True)

                                # Open the extracted netcdf file as an xarray dataset
                                ds = xr.open_dataset(output_file)

                                if variable not in [":LAND:", ":HGT:"]:
                                    extracted_datasets.append(ds)
                                else:
                                    if first_time_step_only:
                                        # Append the dataset to the list
                                        ds = ds.isel(time=0)
                                        extracted_datasets.append(ds)
                                        variables_to_extract[file_extension][variable][
                                            "first_time_step_only"
                                        ] = False

        print("Merging grib2 files:")
        ds = xr.merge(extracted_datasets)

        print("Merging process completed.")
        print("Processing, Renaming and Reshaping the data")

        # Drop the 'level' dimension
        ds = ds.drop_dims("level")

        # Rename variables and dimensions
        ds = ds.rename(
            {
                "latitude": "lat",
                "longitude": "lon",
                "plevel": "level",
                "HGT_surface": "geopotential_at_surface",
                "LAND_surface": "land_sea_mask",
                "PRMSL_meansealevel": "mean_sea_level_pressure",
                "TMP_2maboveground": "2m_temperature",
                "UGRD_10maboveground": "10m_u_component_of_wind",
                "VGRD_10maboveground": "10m_v_component_of_wind",
                "APCP_surface": "total_precipitation_6hr",
                "HGT": "geopotential",
                "TMP": "temperature",
                "SPFH": "specific_humidity",
                "VVEL": "vertical_velocity",
                "UGRD": "u_component_of_wind",
                "VGRD": "v_component_of_wind",
            }
        )

        # Assign 'datetime' as coordinates
        ds = ds.assign_coords(datetime=ds.time)

        # Convert data types
        ds["lat"] = ds["lat"].astype("float32")
        ds["lon"] = ds["lon"].astype("float32")
        ds["level"] = ds["level"].astype("int32")

        # Adjust time values relative to the first time step
        ds["time"] = ds["time"] - ds.time[0]

        # Expand dimensions
        # Shape: [batch, time, lat, lon] or [batch, time, level, lat, lon]
        ds = ds.expand_dims(dim="batch")
        ds["datetime"] = ds["datetime"].expand_dims(dim="batch")

        # Squeeze dimensions
        ds["geopotential_at_surface"] = ds["geopotential_at_surface"].squeeze("batch")
        ds["land_sea_mask"] = ds["land_sea_mask"].squeeze("batch")

        # Update geopotential unit to m2/s2 by multiplying 9.80665
        ds["geopotential_at_surface"] = ds["geopotential_at_surface"] * 9.80665
        ds["geopotential"] = ds["geopotential"] * 9.80665

        # Update total_precipitation_6hr unit to (m) from (kg/m^2)
        ds["total_precipitation_6hr"] = ds["total_precipitation_6hr"] / 1000

        # Define the output NetCDF file
        date = (self.start_datetime + timedelta(hours=6)).strftime("%Y%m%d%H")
        steps = str(len(ds["time"]))

        if self.output_directory is None:
            self.output_directory = os.getcwd()
        output_netcdf = os.path.join(
            self.output_directory,
            f"source-gdas_date-{date}_res-0.25_levels-{self.num_levels}_steps-{steps}.nc",
        )

        # Save the merged dataset as a NetCDF file
        ds.to_netcdf(output_netcdf)
        print(f"Saved output to {output_netcdf}")
        for file in files:
            os.remove(file)

        # Optionally, remove downloaded data
        if not self.keep_downloaded_data:
            self.remove_downloaded_data()

        print(
            f"Process completed successfully. Inputs for GraphCast generated at:\n {output_netcdf}"
        )

    def process_data_with_pygrib(self):
        """Processes downloaded GRIB2 files using pygrib library."""
        # Define the directory where your GRIB2 files are located
        data_directory = self.local_base_directory

        # Get time-varying variables
        variables_to_extract = {
            ".pgrb2.0p25.f000": {
                "2t": {
                    "typeOfLevel": "heightAboveGround",
                    "level": 2,
                },
                "prmsl": {
                    "typeOfLevel": "meanSea",
                    "level": 0,
                },
                "10u, 10v": {
                    "typeOfLevel": "heightAboveGround",
                    "level": 10,
                },
                "w, u, v, q, t, gh": {
                    "typeOfLevel": "isobaricInhPa",
                    "level": [
                        50,
                        100,
                        150,
                        200,
                        250,
                        300,
                        400,
                        500,
                        600,
                        700,
                        850,
                        925,
                        1000,
                    ],
                },
            },
            ".pgrb2.0p25.f006": {
                "tp": {  # total precipitation
                    "typeOfLevel": "surface",
                    "level": 0,
                },
            },
        }

        if self.num_levels == 37:
            variables_to_extract[".pgrb2.0p25.f000"]["w, u, v, q, t, gh"]["level"] = [
                1,
                2,
                3,
                5,
                7,
                10,
                20,
                30,
                50,
                70,
                100,
                150,
                200,
                250,
                300,
                350,
                400,
                450,
                500,
                550,
                600,
                650,
                700,
                750,
                800,
                850,
                900,
                925,
                950,
                975,
                1000,
            ]
            extra_levels = [125, 175, 225, 775, 825, 875]
            file_extension_2b = ".pgrb2b.0p25.f000"

        # Create an empty list to store the extracted datasets
        merge_dss = []
        print("Start extracting variables and associated levels from grib2 files:")
        # Loop through each folder (e.g., gdas.yyyymmdd)
        date_folders = sorted(next(os.walk(data_directory))[1])
        for date_folder in date_folders:
            date_folder_path = os.path.join(data_directory, date_folder)

            # Loop through each hour (e.g., '00', '06', '12', '18')
            for hour in ["00", "06", "12", "18"]:
                subfolder_path = os.path.join(date_folder_path, hour)

                # Check if the subfolder exists before processing
                if os.path.exists(subfolder_path):
                    merge_das = []

                    for file_extension, variables in variables_to_extract.items():
                        pattern = os.path.join(
                            subfolder_path, f"gdas.t*z{file_extension}"
                        )
                        # Use glob to search for files matching the pattern
                        matching_files = glob.glob(pattern)

                        # Check if there's exactly one matching file
                        if len(matching_files) == 1:
                            fname = matching_files[0]
                            print("Found file:", fname)
                        else:
                            print("Error: Found multiple or no matching files.")

                        # open grib file
                        grbs = pygrib.open(fname)

                        for key, value in variables.items():
                            variable_names = key.split(", ")
                            level_type = value["typeOfLevel"]
                            desired_level = value["level"]

                            for var_name in variable_names:
                                print(f"Get variable {var_name} from file {fname}:")
                                da = self.get_dataarray(
                                    grbs, var_name, level_type, desired_level
                                )

                                # extract variables from pgrb2b
                                if (level_type == "isobaricInhPa") & (
                                    self.num_levels == 37
                                ):
                                    fname2b = os.path.join(
                                        subfolder_path,
                                        f"gdas.t{hour}z{file_extension_2b}",
                                    )
                                    grbs2b = pygrib.open(fname2b)
                                    da_extra = self.get_dataarray(
                                        grbs2b, var_name, level_type, extra_levels
                                    )
                                    da_combined = da.combine_first(da_extra)
                                    merge_das.append(da_combined)
                                else:
                                    merge_das.append(da)

                    ds = xr.merge(merge_das)
                    merge_dss.append(ds)
                    ds.close()

        # Concatenate ds
        ds = xr.concat(merge_dss, dim="time")

        # Get 2D static variables
        grbfiles = glob.glob(f"{data_directory}/*/*/*.f000")
        grbfiles.sort()
        # Get lsm/orog from the first file
        grbs = pygrib.open(grbfiles[0])
        level_type = "surface"
        desired_level = 0
        for var_name in ["lsm", "orog"]:
            da = self.get_dataarray(grbs, var_name, level_type, desired_level)
            ds = xr.merge([ds, da])

        ds = ds.rename(
            {
                "lsm": "land_sea_mask",
                "orog": "geopotential_at_surface",
                "prmsl": "mean_sea_level_pressure",
                "2t": "2m_temperature",
                "10u": "10m_u_component_of_wind",
                "10v": "10m_v_component_of_wind",
                "tp": "total_precipitation_6hr",
                "gh": "geopotential",
                "t": "temperature",
                "q": "specific_humidity",
                "w": "vertical_velocity",
                "u": "u_component_of_wind",
                "v": "v_component_of_wind",
            }
        )

        ds = ds.assign_coords(datetime=ds.time)

        # Adjust time values relative to the first time step
        ds["time"] = ds["time"] - ds.time[0]

        # Expand dimensions
        ds = ds.expand_dims(dim="batch")
        ds["datetime"] = ds["datetime"].expand_dims(dim="batch")

        # Squeeze dimensions
        ds["geopotential_at_surface"] = ds["geopotential_at_surface"].squeeze("batch")
        ds["land_sea_mask"] = ds["land_sea_mask"].squeeze("batch")

        # Update geopotential unit to m2/s2 by multiplying 9.80665
        ds["geopotential_at_surface"] = ds["geopotential_at_surface"] * 9.80665
        ds["geopotential"] = ds["geopotential"] * 9.80665

        # Update total_precipitation_6hr unit to (m) from (kg/m^2)
        ds["total_precipitation_6hr"] = ds["total_precipitation_6hr"] / 1000

        # Define the output NetCDF file
        date = (self.start_datetime + timedelta(hours=6)).strftime("%Y%m%d%H")
        steps = str(len(ds["time"]))

        if self.output_directory is None:
            self.output_directory = os.getcwd()
        output_netcdf = os.path.join(
            self.output_directory,
            f"source-gdas_date-{date}_res-0.25_levels-{self.num_levels}_steps-{steps}.nc",
        )

        ds.to_netcdf(output_netcdf)
        ds.close()

        # Optionally, remove downloaded data
        if not self.keep_downloaded_data:
            self.remove_downloaded_data()

        print(
            f"Process completed successfully. Inputs for GraphCast generated at:\n {output_netcdf}"
        )

    def remove_downloaded_data(self):
        """Removes downloaded GRIB2 data from the local directory."""
        print("Removing downloaded grib2 data...")
        try:
            subprocess.run(["rm", "-rf", self.local_base_directory], check=True)
            print("Downloaded data removed.")
        except subprocess.CalledProcessError as e:
            print(f"Error removing downloaded data: {str(e)}")

    def get_dataarray(
        self, grbfile: pygrib.open, var_name: str, level_type: str, desired_level: int
    ) -> xr.Dataset:
        """Extracts a variable from a GRIB2 file as an xarray Dataset.

        Args:
            grbfile: Opened pygrib file object.
            var_name: Name of the variable to extract.
            level_type: Type of level (e.g., 'isobaricInhPa').
            desired_level: Level value.

        Returns:
            xarray Dataset containing the extracted variable.
        """
        # Find the matching grib message
        variable_message = grbfile.select(
            shortName=var_name, typeOfLevel=level_type, level=desired_level
        )

        # create a netcdf dataset using the matching grib message
        lats, lons = variable_message[0].latlons()
        lats = lats[:, 0]
        lons = lons[0, :]

        # check latitude range
        reverse_lat = False
        if lats[0] > 0:
            reverse_lat = True
            lats = lats[::-1]

        steps = variable_message[0].validDate
        if var_name == "tp":
            steps = steps + timedelta(hours=6)

        if len(variable_message) > 2:
            data = []
            for message in variable_message:
                data.append(message.values)
            data = np.array(data)
            if reverse_lat:
                data = data[:, ::-1, :]
        else:
            data = variable_message[0].values
            if reverse_lat:
                data = data[::-1, :]

        if len(data.shape) == 2:
            # Shape: [lat, lon]
            da = xr.Dataset(
                data_vars={var_name: (["lat", "lon"], data.astype("float32"))},
                coords={
                    "lon": lons.astype("float32"),
                    "lat": lats.astype("float32"),
                    "time": steps,
                },
            )
        elif len(data.shape) == 3:
            # Shape: [level, lat, lon]
            da = xr.Dataset(
                data_vars={var_name: (["level", "lat", "lon"], data.astype("float32"))},
                coords={
                    "lon": lons.astype("float32"),
                    "lat": lats.astype("float32"),
                    "level": np.array(desired_level).astype("int32"),
                    "time": steps,
                },
            )

        return da


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and process GDAS data")
    parser.add_argument(
        "start_datetime", help="Start datetime in the format 'YYYYMMDDHH'"
    )
    parser.add_argument("end_datetime", help="End datetime in the format 'YYYYMMDDHH'")
    parser.add_argument(
        "-l",
        "--levels",
        help="number of pressure levels, options: 13, 37",
        default="13",
    )
    parser.add_argument(
        "-m",
        "--method",
        help="method to extact variables from grib2, options: wgrib2, pygrib",
        default="wgrib2",
    )
    parser.add_argument(
        "-s",
        "--source",
        help="the source repository to download gdas grib2 data, options: nomads (up-to-date), s3",
        default="s3",
    )
    parser.add_argument("-o", "--output", help="Output directory for processed data")
    parser.add_argument("-d", "--download", help="Download directory for raw data")
    parser.add_argument(
        "-k", "--keep", help="Keep downloaded data (yes or no)", default="no"
    )

    args = parser.parse_args()

    start_dt = datetime.strptime(args.start_datetime, "%Y%m%d%H")
    end_dt = datetime.strptime(args.end_datetime, "%Y%m%d%H")
    num_levels = int(args.levels)
    source = args.source
    extract_method = args.method
    out_dir = args.output
    dl_dir = args.download
    keep_data = args.keep.lower() == "yes"

    data_processor = GFSDataProcessor(
        start_dt,
        end_dt,
        num_levels,
        source,
        out_dir,
        dl_dir,
        keep_data,
    )
    data_processor.download_data()

    if extract_method == "wgrib2":
        data_processor.process_data_with_wgrib2()
    elif extract_method == "pygrib":
        data_processor.process_data_with_pygrib()
    else:
        raise NotImplementedError(f"Method {extract_method} is not supported!")
