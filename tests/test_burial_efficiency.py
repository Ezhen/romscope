import numpy as np
import pytest
from netCDF4 import Dataset
from datetime import datetime

from romscope.io.burial_efficiency import (
    ROMS_TIME_ORIGIN,
    SEASON_ORDER,
    extract_seasonal_burial_fields,
    roms_time_to_datetime,
)


def test_time_origin_is_1993_not_1858():
    """This script's ROMS run uses a different time origin than
    romscope.io.longterm_dynamics (1858-11-17) -- regression test
    pinning that these must not be conflated.
    """
    assert ROMS_TIME_ORIGIN == datetime(1993, 1, 1, 0, 0, 0)


@pytest.fixture
def constant_value_files(tmp_path):
    """Synthetic files with known constant values, so expected output
    can be computed by hand and checked exactly."""
    ny, nx = 5, 5
    h = np.full((ny, nx), 100.0)
    paths = {}
    for year in (2020, 2021):
        n_time = 12
        ocean_time = np.array([
            (datetime(year, m, 15) - ROMS_TIME_ORIGIN).total_seconds() for m in range(1, 13)
        ])
        his = tmp_path / f"his_{year}.nc"
        avg = tmp_path / f"avg_{year}.nc"
        with Dataset(his, "w", format="NETCDF4") as nc:
            nc.createDimension("s_rho", 5)
            nc.createDimension("eta_rho", ny)
            nc.createDimension("xi_rho", nx)
            nc.createDimension("ocean_time", n_time)
            nc.createVariable("h", "f8", ("eta_rho", "xi_rho"))[:] = h
            nc.createVariable("lat_rho", "f8", ("eta_rho", "xi_rho"))[:] = np.zeros((ny, nx))
            nc.createVariable("lon_rho", "f8", ("eta_rho", "xi_rho"))[:] = np.zeros((ny, nx))
            nc.createVariable("mask_rho", "f8", ("eta_rho", "xi_rho"))[:] = np.ones((ny, nx))
            nc.createVariable("ocean_time", "f8", ("ocean_time",))[:] = ocean_time
            nc.createVariable("boxcon_04", "f8", ("ocean_time", "s_rho", "eta_rho", "xi_rho"))[:] = (
                np.full((n_time, 5, ny, nx), 1.0)
            )
            nc.createVariable("carrem_01", "f8", ("ocean_time", "s_rho", "eta_rho", "xi_rho"))[:] = (
                np.full((n_time, 5, ny, nx), 2.0)
            )
            nc.createVariable("carrem_02", "f8", ("ocean_time", "s_rho", "eta_rho", "xi_rho"))[:] = (
                np.full((n_time, 5, ny, nx), 2.0)
            )
        with Dataset(avg, "w", format="NETCDF4") as nc:
            nc.createDimension("s_rho", 5)
            nc.createDimension("eta_rho", ny)
            nc.createDimension("xi_rho", nx)
            nc.createDimension("ocean_time", n_time)
            nc.createVariable("temp", "f8", ("ocean_time", "s_rho", "eta_rho", "xi_rho"))[:] = (
                np.full((n_time, 5, ny, nx), 10.0)
            )
        paths[year] = (his, avg)
    return paths, tmp_path


def test_seasonal_normalization_exact(constant_value_files):
    """With constant inputs, storage=5.0/timestep (1.0 x 5 layers),
    flux=20.0/timestep ((2+2) x 5 layers); per-month average over
    len(years)*3 timesteps per season should reproduce these exactly.
    """
    _, tmp_path = constant_value_files
    result = extract_seasonal_burial_fields(
        years=[2020, 2021],
        path_template_his=str(tmp_path / "his_{year}.nc"),
        path_template_avg=str(tmp_path / "avg_{year}.nc"),
    )
    for season in SEASON_ORDER:
        assert result.storage[season][0, 0] == pytest.approx(5.0)
        assert result.flux[season][0, 0] == pytest.approx(20.0)
        assert result.burial_efficiency[season][0, 0] == pytest.approx(0.25)


def test_annual_aggregation_exact(constant_value_files):
    _, tmp_path = constant_value_files
    result = extract_seasonal_burial_fields(
        years=[2020, 2021],
        path_template_his=str(tmp_path / "his_{year}.nc"),
        path_template_avg=str(tmp_path / "avg_{year}.nc"),
        include_annual=True,
    )
    assert "Annual" in result.storage
    assert result.storage["Annual"][0, 0] == pytest.approx(5.0)
    assert result.flux["Annual"][0, 0] == pytest.approx(20.0)
    assert result.burial_efficiency["Annual"][0, 0] == pytest.approx(0.25)


def test_no_annual_when_disabled(constant_value_files):
    _, tmp_path = constant_value_files
    result = extract_seasonal_burial_fields(
        years=[2020], path_template_his=str(tmp_path / "his_{year}.nc"),
        path_template_avg=str(tmp_path / "avg_{year}.nc"),
        include_annual=False,
    )
    assert "Annual" not in result.storage
