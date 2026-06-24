import numpy as np
import pytest
from netCDF4 import Dataset
from datetime import datetime, timedelta

from romscope.core.time_coords import parse_cf_time_units, cf_time_to_datetimes
from romscope.io.sst_bias import compute_seasonal_sst_bias, SEASON_ORDER


def test_parse_cf_time_units_seconds():
    origin, spu = parse_cf_time_units("seconds since 1993-01-01 00:00:00")
    assert origin == datetime(1993, 1, 1)
    assert spu == 1


def test_parse_cf_time_units_days():
    origin, spu = parse_cf_time_units("days since 1981-01-01 00:00:00")
    assert origin == datetime(1981, 1, 1)
    assert spu == 86400


def test_cf_time_to_datetimes_roundtrip():
    target = datetime(2020, 6, 15)
    seconds = (target - datetime(1993, 1, 1)).total_seconds()
    result = cf_time_to_datetimes(np.array([seconds]), "seconds since 1993-01-01 00:00:00")
    assert result[0] == target


@pytest.fixture
def zero_bias_files(tmp_path):
    """ROMS month m has value m; satellite days in month m have value
    m + 273.15 K. If month-matching is correct, bias = roms - (sat -
    273.15) = m - m = 0 EXACTLY for every season. Any nonzero result
    means the matching logic is wrong.
    """
    ny, nx = 6, 6
    lon_1d = np.linspace(-3.5, 10, nx)
    lat_1d = np.linspace(48.5, 59, ny)
    lon2d, lat2d = np.meshgrid(lon_1d, lat_1d)
    year = 2020
    roms_origin = datetime(1993, 1, 1)
    sat_origin = datetime(1981, 1, 1)

    roms_path = tmp_path / "roms.nc"
    roms_times = np.array([(datetime(year, m, 15) - roms_origin).total_seconds() for m in range(1, 13)])
    with Dataset(roms_path, "w", format="NETCDF4") as nc:
        nc.createDimension("eta_rho", ny)
        nc.createDimension("xi_rho", nx)
        nc.createDimension("s_rho", 3)
        nc.createDimension("ocean_time", 12)
        nc.createVariable("lon_rho", "f8", ("eta_rho", "xi_rho"))[:] = lon2d
        nc.createVariable("lat_rho", "f8", ("eta_rho", "xi_rho"))[:] = lat2d
        t = nc.createVariable("ocean_time", "f8", ("ocean_time",))
        t[:] = roms_times
        t.units = "seconds since 1993-01-01 00:00:00"
        temp = nc.createVariable("temp", "f8", ("ocean_time", "s_rho", "eta_rho", "xi_rho"))
        for m in range(12):
            temp[m, -1] = float(m + 1)

    sat_path = tmp_path / "sat.nc"
    n_days = 366
    sat_days = np.array([
        (datetime(year, 1, 1) + timedelta(days=d) - sat_origin).total_seconds() / 86400
        for d in range(n_days)
    ])
    sat_months = np.array([(datetime(year, 1, 1) + timedelta(days=d)).month for d in range(n_days)])
    with Dataset(sat_path, "w", format="NETCDF4") as nc:
        nc.createDimension("lat", ny)
        nc.createDimension("lon", nx)
        nc.createDimension("time", n_days)
        t = nc.createVariable("time", "f8", ("time",))
        t[:] = sat_days
        t.units = "days since 1981-01-01 00:00:00"
        sst = nc.createVariable("analysed_sst", "f8", ("time", "lat", "lon"))
        for d in range(n_days):
            sst[d] = float(sat_months[d]) + 273.15

    return roms_path, sat_path


def test_month_matching_gives_exact_zero_bias(zero_bias_files):
    """Regression test for the original script's i*30:i*30+30 fixed
    index approximation, replaced here with calendar-based matching.
    With the constructed values, correct matching gives EXACTLY zero
    bias for every season.
    """
    roms_path, sat_path = zero_bias_files
    result = compute_seasonal_sst_bias(
        years=[2020],
        path_template_roms=str(roms_path),
        path_template_satellite=str(sat_path),
    )
    for season in SEASON_ORDER:
        assert np.allclose(result.bias[season], 0.0, atol=1e-9)
        assert result.n_months_per_season[season] == 3


def test_month_matching_detects_corruption(zero_bias_files):
    """Confirm the zero-bias test has real teeth: corrupting one
    month's ROMS value should produce a detectable nonzero bias in
    that month's season."""
    roms_path, sat_path = zero_bias_files
    with Dataset(roms_path, "r+") as nc:
        nc.variables["temp"][5, -1] = 999.0  # June -> Summer

    result = compute_seasonal_sst_bias(
        years=[2020], path_template_roms=str(roms_path), path_template_satellite=str(sat_path),
    )
    assert not np.allclose(result.bias["Summer"], 0.0, atol=1e-6)
    # other seasons should remain unaffected
    for season in ("Winter", "Spring", "Autumn"):
        assert np.allclose(result.bias[season], 0.0, atol=1e-9)
