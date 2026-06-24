import numpy as np
import pytest
from netCDF4 import Dataset

from romscope.io.tides import load_grid, load_tpxo_constituents


@pytest.fixture
def synthetic_tpxo_files(tmp_path):
    ny, nx = 8, 8
    lon_1d = np.linspace(-3, 10.8, nx)
    lat_1d = np.linspace(48, 59.6, ny)
    lon2d, lat2d = np.meshgrid(lon_1d, lat_1d)
    m2_amp = np.full((ny, nx), 1.5)
    s2_amp = np.full((ny, nx), 0.6)
    m2_phase = np.full((ny, nx), 123.0)

    tides_path = tmp_path / "tides.nc"
    with Dataset(tides_path, "w", format="NETCDF4") as nc:
        nc.createDimension("constituent", 2)
        nc.createDimension("eta_rho", ny)
        nc.createDimension("xi_rho", nx)
        nc.createVariable("tide_Eamp", "f8", ("constituent", "eta_rho", "xi_rho"))[:] = (
            np.stack([m2_amp, s2_amp])
        )
        nc.createVariable("tide_Ephase", "f8", ("constituent", "eta_rho", "xi_rho"))[:] = (
            np.stack([m2_phase, m2_phase])
        )

    grid_path = tmp_path / "grid.nc"
    with Dataset(grid_path, "w", format="NETCDF4") as nc:
        nc.createDimension("eta_rho", ny)
        nc.createDimension("xi_rho", nx)
        nc.createVariable("lon_rho", "f8", ("eta_rho", "xi_rho"))[:] = lon2d
        nc.createVariable("lat_rho", "f8", ("eta_rho", "xi_rho"))[:] = lat2d
        nc.createVariable("mask_rho", "f8", ("eta_rho", "xi_rho"))[:] = np.ones((ny, nx))

    return tides_path, grid_path


def test_load_tpxo_constituents_values(synthetic_tpxo_files):
    tides_path, _ = synthetic_tpxo_files
    field = load_tpxo_constituents(tides_path)
    assert np.allclose(field.m2_amplitude, 1.5)
    assert np.allclose(field.s2_amplitude, 0.6)
    assert np.allclose(field.m2_phase, 123.0)


def test_load_tpxo_s2_phase_is_nan(synthetic_tpxo_files):
    """The original script never reads S2 phase -- confirm romscope's
    loader preserves that, rather than silently fabricating it."""
    tides_path, _ = synthetic_tpxo_files
    field = load_tpxo_constituents(tides_path)
    assert np.all(np.isnan(field.s2_phase))


def test_load_grid(synthetic_tpxo_files):
    _, grid_path = synthetic_tpxo_files
    grid = load_grid(grid_path)
    assert grid.lon.shape == grid.lat.shape == grid.mask.shape
