import numpy as np
import pytest
from netCDF4 import Dataset
from datetime import datetime, timedelta

from romscope.io.photic_depth import (
    _month_to_season,
    load_cmems_seasonal_zeu,
    load_roms_seasonal_photic,
    CMEMS_TIME_ORIGIN,
    ROMS_TIME_ORIGIN,
    SEASON_ORDER,
)


@pytest.mark.parametrize("month,expected", [
    (1, "autumn-winter"), (2, "autumn-winter"), (12, "autumn-winter"),
    (9, "autumn-winter"), (10, "autumn-winter"), (11, "autumn-winter"),
    (3, "spring"), (4, "spring"), (5, "spring"),
    (6, "summer"), (7, "summer"), (8, "summer"),
])
def test_month_to_season_matches_original_row_modulo_trace(month, expected):
    """Regression test pinning the exact bucketing produced by the
    original script's `np.where(season==m)[0][0] % 3` indirection --
    confirmed by direct trace, not just re-derived from the dict."""
    assert _month_to_season(month) == expected


def test_two_time_origins_are_distinct():
    assert CMEMS_TIME_ORIGIN == datetime(1970, 1, 1)
    assert ROMS_TIME_ORIGIN == datetime(1993, 1, 1)
    assert CMEMS_TIME_ORIGIN != ROMS_TIME_ORIGIN


@pytest.fixture
def synthetic_cmems_file(tmp_path):
    ny, nx = 4, 4
    times = np.array([
        (datetime(2020, m, 15) - CMEMS_TIME_ORIGIN).total_seconds() for m in range(1, 13)
    ])
    zeu = np.zeros((12, ny, nx))
    for m in range(12):
        zeu[m] = float(m + 1)

    path = tmp_path / "cmems.nc"
    with Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("time", 12)
        nc.createDimension("lat", ny)
        nc.createDimension("lon", nx)
        nc.createVariable("time", "f8", ("time",))[:] = times
        nc.createVariable("latitude", "f8", ("lat",))[:] = np.linspace(48, 60, ny)
        nc.createVariable("longitude", "f8", ("lon",))[:] = np.linspace(-3, 11, nx)
        nc.createVariable("zeu", "f8", ("time", "lat", "lon"))[:] = zeu
    return path


def test_cmems_seasonal_means_exact(synthetic_cmems_file):
    lon, lat, zeu_by_season = load_cmems_seasonal_zeu(synthetic_cmems_file)
    expected = {
        "autumn-winter": (9 + 10 + 11 + 12 + 1 + 2) / 6,
        "spring": (3 + 4 + 5) / 3,
        "summer": (6 + 7 + 8) / 3,
    }
    for season, exp in expected.items():
        assert zeu_by_season[season][0, 0] == pytest.approx(exp)


@pytest.fixture
def synthetic_roms_file(tmp_path):
    ny, nx = 4, 4
    n_roms = 24
    times = []
    photic = np.zeros((n_roms, ny, nx))
    for i in range(n_roms):
        m = min((i // 2) + 1, 12)
        dt = datetime(2020, m, 15) if i % 2 == 0 else datetime(2020, m, 16)
        times.append((dt - ROMS_TIME_ORIGIN).total_seconds())
        photic[i] = float(m)

    path = tmp_path / "roms.nc"
    with Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("ocean_time", n_roms)
        nc.createDimension("eta_rho", ny)
        nc.createDimension("xi_rho", nx)
        nc.createVariable("ocean_time", "f8", ("ocean_time",))[:] = times
        nc.createVariable("lon_rho", "f8", ("eta_rho", "xi_rho"))[:] = np.zeros((ny, nx))
        nc.createVariable("lat_rho", "f8", ("eta_rho", "xi_rho"))[:] = np.zeros((ny, nx))
        nc.createVariable("Photic", "f8", ("ocean_time", "eta_rho", "xi_rho"))[:] = photic
    return path


def test_roms_seasonal_means_exact_with_stride(synthetic_roms_file):
    lon, lat, photic_by_season = load_roms_seasonal_photic(synthetic_roms_file, time_stride=2)
    expected = {
        "autumn-winter": (9 + 10 + 11 + 12 + 1 + 2) / 6,
        "spring": (3 + 4 + 5) / 3,
        "summer": (6 + 7 + 8) / 3,
    }
    for season, exp in expected.items():
        assert photic_by_season[season][0, 0] == pytest.approx(exp)


def test_roms_zero_values_become_nan(tmp_path):
    ny, nx = 3, 3
    photic = np.zeros((2, ny, nx))
    times = [
        (datetime(2020, 6, 15) - ROMS_TIME_ORIGIN).total_seconds(),
        (datetime(2020, 7, 15) - ROMS_TIME_ORIGIN).total_seconds(),
    ]
    path = tmp_path / "roms_zero.nc"
    with Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("ocean_time", 2)
        nc.createDimension("eta_rho", ny)
        nc.createDimension("xi_rho", nx)
        nc.createVariable("ocean_time", "f8", ("ocean_time",))[:] = times
        nc.createVariable("lon_rho", "f8", ("eta_rho", "xi_rho"))[:] = np.zeros((ny, nx))
        nc.createVariable("lat_rho", "f8", ("eta_rho", "xi_rho"))[:] = np.zeros((ny, nx))
        nc.createVariable("Photic", "f8", ("ocean_time", "eta_rho", "xi_rho"))[:] = photic

    lon, lat, result = load_roms_seasonal_photic(path, time_stride=1)
    assert np.isnan(result["summer"][0, 0])
