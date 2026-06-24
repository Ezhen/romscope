import numpy as np
import pytest
from netCDF4 import Dataset

from romscope.io.currents import load_grid, load_tpxo_current_speed


@pytest.fixture
def synthetic_tpxo_current_files(tmp_path):
    ny, nx = 6, 6
    m2_speed = np.full((ny, nx), 0.8)
    s2_speed = np.full((ny, nx), 0.3)

    tides_path = tmp_path / "tides.nc"
    with Dataset(tides_path, "w", format="NETCDF4") as nc:
        nc.createDimension("constituent", 2)
        nc.createDimension("eta_rho", ny)
        nc.createDimension("xi_rho", nx)
        nc.createVariable("tide_Cmax", "f8", ("constituent", "eta_rho", "xi_rho"))[:] = (
            np.stack([m2_speed, s2_speed])
        )

    grid_path = tmp_path / "grid.nc"
    with Dataset(grid_path, "w", format="NETCDF4") as nc:
        nc.createDimension("eta_rho", ny)
        nc.createDimension("xi_rho", nx)
        nc.createVariable("lon_rho", "f8", ("eta_rho", "xi_rho"))[:] = np.zeros((ny, nx))
        nc.createVariable("lat_rho", "f8", ("eta_rho", "xi_rho"))[:] = np.zeros((ny, nx))
        nc.createVariable("mask_rho", "f8", ("eta_rho", "xi_rho"))[:] = np.ones((ny, nx))

    return tides_path, grid_path


def test_load_tpxo_current_speed(synthetic_tpxo_current_files):
    tides_path, _ = synthetic_tpxo_current_files
    field = load_tpxo_current_speed(tides_path)
    assert np.allclose(field.m2_speed, 0.8)
    assert np.allclose(field.s2_speed, 0.3)


def test_load_grid(synthetic_tpxo_current_files):
    _, grid_path = synthetic_tpxo_current_files
    grid = load_grid(grid_path)
    assert grid.lon.shape == grid.lat.shape
