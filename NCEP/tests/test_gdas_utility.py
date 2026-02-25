from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from datetime import datetime
from NCEP.gdas_utility import GFSDataProcessor

def test_data_processor_init():
    start_dt = datetime(2023, 1, 1, 0)
    end_dt = datetime(2023, 1, 1, 6)
    processor = GFSDataProcessor(start_dt, end_dt, num_pressure_levels=13)
    assert processor.num_levels == 13
    assert processor.download_source == "nomads"

def test_unit_conversions():
    # Mocking a dataset to test the renaming and unit conversion logic
    # This logic is currently embedded in process_data_with_wgrib2 and process_data_with_pygrib
    # For a proper unit test, we should refactor that logic into a separate method.
    pass

@pytest.fixture
def processor():
    start_dt = datetime(2023, 1, 1, 0)
    end_dt = datetime(2023, 1, 1, 6)
    return GFSDataProcessor(start_dt, end_dt, num_pressure_levels=13)

def test_local_base_directory(processor):
    assert "noaa-gfs-bdp-pds_13" in processor.local_base_directory

def test_file_formats(processor):
    assert "pgrb2.0p25.f000" in processor.file_formats
    assert "pgrb2.0p25.f006" in processor.file_formats
