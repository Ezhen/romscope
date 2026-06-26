import numpy as np
import pytest
from netCDF4 import Dataset

from romscope.io.residual_currents import load_grid, load_residual_currents


@pytest.fixture
def month_indexed_file(tmp_path):
    """u/v value per month = month number (1-12) / 2*month number, so
    every seasonal mean has a hand-calculable exact expected value."""
    ny, nx = 3, 3
    u_monthly = np.zeros((12, ny, nx))
    v_monthly = np.zeros((12, ny, nx))
    for m in range(12):
        u_monthly[m] = float(m + 1)
        v_monthly[m] = float(m + 1) * 2

    path = tmp_path / "residual.nc"
    with Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("eta_rho", ny)
        nc.createDimension("xi_rho", nx)
        nc.createDimension("ocean_time", 12)
        nc.createVariable("ubar_eastward", "f8", ("ocean_time", "eta_rho", "xi_rho"))[:] = u_monthly
        nc.createVariable("vbar_northward", "f8", ("ocean_time", "eta_rho", "xi_rho"))[:] = v_monthly
        nc.createVariable("lon_rho", "f8", ("eta_rho", "xi_rho"))[:] = np.zeros((ny, nx))
        nc.createVariable("lat_rho", "f8", ("eta_rho", "xi_rho"))[:] = np.zeros((ny, nx))
        nc.createVariable("mask_rho", "f8", ("eta_rho", "xi_rho"))[:] = np.ones((ny, nx))
    return path


def test_seasonal_means_exact(month_indexed_file):
    result = load_residual_currents(month_indexed_file)
    expected_u = {
        "Winter": (1 + 2 + 12) / 3,
        "Spring": (3 + 4 + 5) / 3,
        "Summer": (6 + 7 + 8) / 3,
        "Autumn": (9 + 10 + 11) / 3,
        "Annual": sum(range(1, 13)) / 12,
    }
    for season, exp_u in expected_u.items():
        assert result.u[season][0, 0] == pytest.approx(exp_u)
        assert result.v[season][0, 0] == pytest.approx(exp_u * 2)


def test_seasons_are_genuinely_distinct(month_indexed_file):
    """Regression test for the original script's live behaviour:
    the 'single' branch always averaged the full year regardless of
    the season label, producing 5 identical outputs. Confirm romscope
    produces 4 genuinely distinct seasonal means."""
    result = load_residual_currents(month_indexed_file)
    values = [result.u[s][0, 0] for s in ("Winter", "Spring", "Summer", "Autumn")]
    assert len(set(values)) == 4


def test_variable_name_fallback(tmp_path):
    ny, nx = 2, 2
    path = tmp_path / "fallback.nc"
    with Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("eta_rho", ny)
        nc.createDimension("xi_rho", nx)
        nc.createDimension("ocean_time", 12)
        nc.createVariable("ubar_east", "f8", ("ocean_time", "eta_rho", "xi_rho"))[:] = np.full((12, ny, nx), 1.5)
        nc.createVariable("vbar_north", "f8", ("ocean_time", "eta_rho", "xi_rho"))[:] = np.full((12, ny, nx), 2.5)
        nc.createVariable("longitude", "f8", ("eta_rho", "xi_rho"))[:] = np.zeros((ny, nx))
        nc.createVariable("latitude", "f8", ("eta_rho", "xi_rho"))[:] = np.zeros((ny, nx))
        nc.createVariable("mask", "f8", ("eta_rho", "xi_rho"))[:] = np.ones((ny, nx))

    result = load_residual_currents(path)
    assert result.u["Annual"][0, 0] == pytest.approx(1.5)

    grid = load_grid(path)
    assert grid.lon.shape == (ny, nx)


def test_missing_variable_raises_clear_error(tmp_path):
    path = tmp_path / "missing.nc"
    with Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("eta_rho", 2)
        nc.createDimension("xi_rho", 2)
        nc.createDimension("ocean_time", 12)
        nc.createVariable("something_else", "f8", ("ocean_time", "eta_rho", "xi_rho"))[:] = np.zeros((12, 2, 2))

    with pytest.raises(KeyError, match="None of the candidate variable names"):
        load_residual_currents(path)


def test_rejects_wrong_time_length(tmp_path):
    path = tmp_path / "bad_time.nc"
    with Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("eta_rho", 2)
        nc.createDimension("xi_rho", 2)
        nc.createDimension("ocean_time", 6)  # wrong, not 12
        nc.createVariable("ubar_eastward", "f8", ("ocean_time", "eta_rho", "xi_rho"))[:] = np.zeros((6, 2, 2))
        nc.createVariable("vbar_northward", "f8", ("ocean_time", "eta_rho", "xi_rho"))[:] = np.zeros((6, 2, 2))

    with pytest.raises(ValueError, match="Expected exactly 12"):
        load_residual_currents(path)
