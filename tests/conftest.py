"""
Shared pytest fixtures: synthetic ROMS grid + sediment history NetCDF
files, matching real variable names/shapes, so tests don't depend on
access to actual CECI/NIC5 data.
"""

import numpy as np
import pytest
from netCDF4 import Dataset


@pytest.fixture
def synthetic_grid_file(tmp_path):
    ny, nx = 40, 30
    lon_1d = np.linspace(-4.0, 10.5, nx)
    lat_1d = np.linspace(50.5, 59.6, ny)
    lon2d, lat2d = np.meshgrid(lon_1d, lat_1d)

    depth_positive_down = 30 + 60 * np.exp(
        -(((lon2d - 1) ** 2) / 10 + ((lat2d - 55) ** 2) / 6)
    )
    mask_rho = np.ones((ny, nx))
    mask_rho[:, :3] = 0

    path = tmp_path / "grid.nc"
    with Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("eta_rho", ny)
        nc.createDimension("xi_rho", nx)
        nc.createVariable("lon_rho", "f8", ("eta_rho", "xi_rho"))[:] = lon2d
        nc.createVariable("lat_rho", "f8", ("eta_rho", "xi_rho"))[:] = lat2d
        nc.createVariable("mask_rho", "f8", ("eta_rho", "xi_rho"))[:] = mask_rho
        nc.createVariable("h", "f8", ("eta_rho", "xi_rho"))[:] = depth_positive_down
    return path


@pytest.fixture
def synthetic_history_file(tmp_path):
    ny, nx = 40, 30
    lon_1d = np.linspace(-4.0, 10.5, nx)
    gradient = (lon_1d - lon_1d.min()) / (lon_1d.max() - lon_1d.min())
    mud_frac_single_class = np.tile(gradient * 0.5, (ny, 1))

    n_time, n_bed_layer = 2, 1
    path = tmp_path / "history.nc"
    with Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("ocean_time", n_time)
        nc.createDimension("Nbed", n_bed_layer)
        nc.createDimension("eta_rho", ny)
        nc.createDimension("xi_rho", nx)
        v = nc.createVariable("mudfrac_01", "f8", ("ocean_time", "Nbed", "eta_rho", "xi_rho"))
        for t in range(n_time):
            v[t, 0] = mud_frac_single_class
    return path


@pytest.fixture
def synthetic_river_file(tmp_path):
    n_rivers, n_time = 17, 10
    rng = np.random.default_rng(42)
    x_index = rng.integers(3, 30, size=n_rivers)
    e_index = rng.integers(0, 40, size=n_rivers)
    transport = rng.uniform(-500, -10, size=(n_time, n_rivers))

    path = tmp_path / "rivers.nc"
    with Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("river", n_rivers)
        nc.createDimension("river_time", n_time)
        nc.createVariable("river_Xposition", "f8", ("river",))[:] = x_index
        nc.createVariable("river_Eposition", "f8", ("river",))[:] = e_index
        nc.createVariable("river_transport", "f8", ("river_time", "river"))[:] = transport
    return path
