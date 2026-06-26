import numpy as np
import pytest
from netCDF4 import Dataset
from datetime import datetime

from romscope.io.chlorophyll import (
    load_cmems_seasonal_chlorophyll,
    load_roms_seasonal_chlorophyll,
    SEASON_ORDER,
)


@pytest.fixture
def synthetic_cmems_file(tmp_path):
    CMEMS_ORIGIN = datetime(1900, 1, 1)
    ny, nx = 4, 4
    times = np.array([(datetime(2020, m, 15) - CMEMS_ORIGIN).days for m in range(1, 13)])
    chl = np.zeros((12, ny, nx))
    for m in range(12):
        chl[m] = float(m + 1)

    path = tmp_path / "cmems.nc"
    with Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("time", 12)
        nc.createDimension("lat", ny)
        nc.createDimension("lon", nx)
        nc.createVariable("time", "f8", ("time",))[:] = times
        nc.createVariable("lat", "f8", ("lat",))[:] = np.linspace(48, 60, ny)
        nc.createVariable("lon", "f8", ("lon",))[:] = np.linspace(-3, 11, nx)
        nc.createVariable("CHL", "f8", ("time", "lat", "lon"))[:] = chl
    return path


def test_cmems_seasonal_means_exact(synthetic_cmems_file):
    lon, lat, chl_by_season = load_cmems_seasonal_chlorophyll(synthetic_cmems_file)
    expected = {
        "autumn-winter": (1 + 2 + 9 + 10 + 11 + 12) / 6,
        "spring": (3 + 4 + 5) / 3,
        "summer": (6 + 7 + 8) / 3,
    }
    for season, exp in expected.items():
        assert chl_by_season[season][0, 0] == pytest.approx(exp)


@pytest.fixture
def synthetic_roms_file(tmp_path):
    ROMS_ORIGIN = datetime(1993, 1, 1)
    ny, nx = 4, 4
    n_depth = 5
    lat_rho = np.full((ny, nx), 52.0)
    n_time = 12
    times = np.array([(datetime(2020, m, 15) - ROMS_ORIGIN).total_seconds() for m in range(1, 13)])

    # Real ROMS phytoplankton/NO3 have a depth axis: [time, s_rho, eta, xi].
    # The loader reads [i, -1] for the surface layer -- the fixture must
    # have that axis too, or [-1] silently slices the wrong dimension
    # entirely (confirmed during development: an earlier version of this
    # fixture omitted the depth axis, which made [i,-1] slice the last
    # ETA ROW instead of the surface layer, masking what looked like a
    # loader bug but was actually a fixture-shape mismatch).
    phyt = np.full((n_time, n_depth, ny, nx), 1.0)
    nutr = np.full((n_time, n_depth, ny, nx), 1.0)
    phyt[6, -1, 0, 0] = 100000.0  # corrupt July's SURFACE layer at cell (0,0)

    path = tmp_path / "roms.nc"
    with Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("ocean_time", n_time)
        nc.createDimension("s_rho", n_depth)
        nc.createDimension("eta_rho", ny)
        nc.createDimension("xi_rho", nx)
        t = nc.createVariable("ocean_time", "f8", ("ocean_time",))
        t[:] = times
        t.units = "seconds since 1993-01-01 00:00:00"
        nc.createVariable("lat_rho", "f8", ("eta_rho", "xi_rho"))[:] = lat_rho
        nc.createVariable("lon_rho", "f8", ("eta_rho", "xi_rho"))[:] = np.zeros((ny, nx))
        nc.createVariable("mask_rho", "f8", ("eta_rho", "xi_rho"))[:] = np.ones((ny, nx))
        nc.createVariable("phytoplankton", "f8", ("ocean_time", "s_rho", "eta_rho", "xi_rho"))[:] = phyt
        nc.createVariable("NO3", "f8", ("ocean_time", "s_rho", "eta_rho", "xi_rho"))[:] = nutr
    return path


def test_roms_capped_cell_matches_uncapped_cell_exactly(synthetic_roms_file):
    """The key regression test: a cell with one capped (excluded)
    timestep should have the SAME seasonal mean as a cell that was
    never corrupted, proving per-cell exclusion (not zero-dilution)."""
    result = load_roms_seasonal_chlorophyll(synthetic_roms_file)
    expected_normal = 1.0 * 62.0 * (0.05 * 0.5) * 1.0
    assert result["summer"][1, 1] == pytest.approx(expected_normal)
    assert result["summer"][0, 0] == pytest.approx(expected_normal)


def test_roms_no_cap_reproduces_original_bug(synthetic_roms_file):
    result = load_roms_seasonal_chlorophyll(synthetic_roms_file, sanity_cap=None)
    assert result["summer"][0, 0] > 1000
