import numpy as np
import pytest
from netCDF4 import Dataset

from romscope.core.types import GridData
from romscope.plot.remineralization import (
    compare_remineralization_at_stations,
    load_station_observations,
)


@pytest.fixture
def remin_grid(tmp_path):
    ny, nx = 30, 30
    lon_1d = np.linspace(-4, 10.5, nx)
    lat_1d = np.linspace(48, 60, ny)
    lon2d, lat2d = np.meshgrid(lon_1d, lat_1d)
    mask = np.ones((ny, nx))
    mask[:, :5] = 0
    return GridData(lon=lon2d, lat=lat2d, mask=mask)


@pytest.fixture
def remin_history_files(tmp_path):
    ny, nx = 30, 30
    n_time, n_bed = 12, 30
    paths = {}
    for year in (2020, 2021):
        rng = np.random.default_rng(year)
        path = tmp_path / f"history_{year}.nc"
        with Dataset(path, "w", format="NETCDF4") as nc:
            nc.createDimension("ocean_time", n_time)
            nc.createDimension("Nbed", n_bed)
            nc.createDimension("eta_rho", ny)
            nc.createDimension("xi_rho", nx)
            for var in ("carrem_01", "carrem_02", "carrem_04", "carrem_06"):
                nc.createVariable(var, "f8", ("ocean_time", "Nbed", "eta_rho", "xi_rho"))[:] = (
                    rng.uniform(1e-6, 5e-5, size=(n_time, n_bed, ny, nx))
                )
        paths[year] = path
    return paths


def test_yerr_is_per_station_not_scalar(remin_grid, remin_history_files):
    """Regression test for the original script's bug: yerr must vary by
    station (computed across years per station), not be a single
    repeated scalar (which is what computing std AFTER averaging
    across years produces).
    """
    names = ["S1", "S2", "S3"]
    lon = np.array([0.0, 3.0, 6.0])
    lat = np.array([50.5, 54.0, 57.0])
    observed = {
        "oxic": np.zeros(3), "denitrification": np.zeros(3), "anoxic": np.zeros(3),
    }

    comparison = compare_remineralization_at_stations(
        remin_grid, names, lon, lat, observed,
        history_files_by_year=remin_history_files,
        time_index=4, n_depth_layers=10,
    )

    yerr = comparison.model_yerr["oxic"]
    assert yerr.shape == (3,)
    # with random per-cell data across 2 years, station-specific yerr
    # values should differ (not all identical, as the old bug would give)
    assert len(set(np.round(yerr, 6))) > 1


def test_load_station_observations_exclude_f770():
    obs = load_station_observations(exclude=["F770"])
    assert "F770" not in obs.names
    assert len(obs.names) == 10
