import numpy as np
import pytest

from romscope.io.roms import load_grid, load_bathymetry, load_mud_fraction, DEPTH_FLOOR_M


def test_load_grid_shapes(synthetic_grid_file):
    grid = load_grid(synthetic_grid_file)
    assert grid.lon.shape == grid.lat.shape == grid.mask.shape


def test_load_bathymetry_floor_and_mask(synthetic_grid_file):
    bathy = load_bathymetry(synthetic_grid_file)
    assert np.nanmin(bathy.values) >= DEPTH_FLOOR_M
    # land strip (mask_rho==0 in the first 3 columns) should be NaN
    assert np.isnan(bathy.values[:, :3]).all()
    assert bathy.units == "m"


def test_load_mud_fraction_scaling(synthetic_history_file):
    mud = load_mud_fraction(synthetic_history_file, n_mud_classes=2)
    # fixture's single-class fraction tops out at 0.5 -> total mud % tops out at 100
    assert mud.values.max() == pytest.approx(100.0, abs=1.0)
    assert mud.values.min() == pytest.approx(0.0, abs=1.0)
    assert mud.units == "%"


def test_load_mud_fraction_n_classes_override(synthetic_history_file):
    mud_x1 = load_mud_fraction(synthetic_history_file, n_mud_classes=1)
    mud_x2 = load_mud_fraction(synthetic_history_file, n_mud_classes=2)
    assert np.allclose(mud_x2.values, mud_x1.values * 2)
