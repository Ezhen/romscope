import numpy as np
import pytest
from netCDF4 import Dataset

from romscope.core.index_masking import build_index_polygon_mask, ce2coast_invalid_domain_mask
from romscope.io.oxic_remineralization import load_seasonal_oxygen_consumption, SEASON_ORDER


def test_ce2coast_invalid_domain_mask_matches_known_values():
    """Regression test pinning the exact cell count of the original
    script's hardcoded polygon exclusion, confirmed against Eugene's
    description (a known invalid-domain region for the CE2COAST grid).
    """
    mask = ce2coast_invalid_domain_mask((250, 50))
    assert mask.sum() == 392
    ys, xs = np.where(mask)
    assert ys.min() == 225 and ys.max() == 238
    assert xs.min() == 1 and xs.max() == 33


def test_build_index_polygon_mask_generic():
    # simple square in index space
    vertices = [(0, 0), (5, 0), (5, 5), (0, 5)]
    mask = build_index_polygon_mask((10, 10), vertices, (0, 10), (0, 10))
    assert mask[2, 2] == True
    assert mask[8, 8] == False


@pytest.fixture
def synthetic_history_file(tmp_path):
    ny, nx, n_bed = 20, 20, 10
    rng = np.random.default_rng(3)
    path = tmp_path / "history.nc"
    boxcon_03 = np.zeros((12, n_bed, ny, nx))
    for m in range(12):
        seasonal_factor = max(1.0 + 2.0 * np.sin((m - 2) * np.pi / 6), 0.2)
        boxcon_03[m] = -1 * seasonal_factor * rng.uniform(1e-6, 5e-6, size=(n_bed, ny, nx))
    with Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("month", 12)
        nc.createDimension("Nbed", n_bed)
        nc.createDimension("eta_rho", ny)
        nc.createDimension("xi_rho", nx)
        nc.createVariable("boxcon_03", "f8", ("month", "Nbed", "eta_rho", "xi_rho"))[:] = boxcon_03
    return path


def test_seasonal_oxygen_consumption_summer_exceeds_winter(synthetic_history_file):
    seasonal = load_seasonal_oxygen_consumption(synthetic_history_file)
    assert set(seasonal.keys()) == set(SEASON_ORDER)
    assert np.nanmean(seasonal["Summer"]) > np.nanmean(seasonal["Winter"])


def test_seasonal_oxygen_consumption_rejects_wrong_time_length(tmp_path):
    path = tmp_path / "bad_history.nc"
    with Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("month", 6)  # wrong -- not 12
        nc.createDimension("Nbed", 5)
        nc.createDimension("eta_rho", 4)
        nc.createDimension("xi_rho", 4)
        nc.createVariable("boxcon_03", "f8", ("month", "Nbed", "eta_rho", "xi_rho"))[:] = np.zeros((6, 5, 4, 4))

    with pytest.raises(ValueError, match="Expected exactly 12"):
        load_seasonal_oxygen_consumption(path)
