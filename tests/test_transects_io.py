import numpy as np
import pytest
from netCDF4 import Dataset

from romscope.io.transects import compute_transect_transport_time_series


@pytest.fixture
def synthetic_multiyear_files(tmp_path):
    ny, nx = 250, 180
    h = np.full((ny, nx), 100.0)
    angle = np.zeros((ny, nx))

    paths = {}
    for year in (2020, 2021):
        rng = np.random.default_rng(year)
        u_monthly = rng.uniform(-0.3, 0.3, size=(12, ny, nx))
        v_monthly = rng.uniform(-0.3, 0.3, size=(12, ny, nx))
        path = tmp_path / f"currents_{year}.nc"
        with Dataset(path, "w", format="NETCDF4") as nc:
            nc.createDimension("eta_rho", ny)
            nc.createDimension("xi_rho", nx)
            nc.createDimension("ocean_time", 12)
            nc.createVariable("ubar_east", "f8", ("ocean_time", "eta_rho", "xi_rho"))[:] = u_monthly
            nc.createVariable("vbar_north", "f8", ("ocean_time", "eta_rho", "xi_rho"))[:] = v_monthly
        paths[year] = path
    return paths, h, angle, tmp_path


def test_time_series_mean_and_std(synthetic_multiyear_files):
    paths, h, angle, tmp_path = synthetic_multiyear_files
    series = compute_transect_transport_time_series(
        years=[2020, 2021],
        path_template=str(tmp_path / "currents_{year}.nc"),
        h=h, angle=angle,
    )
    mean, std = series.mean_and_std("dover", "winter")
    assert isinstance(mean, float)
    assert isinstance(std, float)

    t_mean, t_std = series.trench_mean_and_std("summer", "candidate_3_v_193_235_172_active_in_source")
    assert isinstance(t_mean, float)


def test_variable_name_fallback(tmp_path):
    ny, nx = 250, 180
    h = np.full((ny, nx), 100.0)
    angle = np.zeros((ny, nx))
    path = tmp_path / "currents_2020.nc"
    with Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("eta_rho", ny)
        nc.createDimension("xi_rho", nx)
        nc.createDimension("ocean_time", 12)
        # use the OTHER naming convention (eastward/northward)
        nc.createVariable("ubar_eastward", "f8", ("ocean_time", "eta_rho", "xi_rho"))[:] = (
            np.full((12, ny, nx), 0.1)
        )
        nc.createVariable("vbar_northward", "f8", ("ocean_time", "eta_rho", "xi_rho"))[:] = (
            np.full((12, ny, nx), 0.1)
        )

    series = compute_transect_transport_time_series(
        years=[2020], path_template=str(tmp_path / "currents_{year}.nc"), h=h, angle=angle,
    )
    mean, _ = series.mean_and_std("dover", "year")
    assert not np.isnan(mean)
