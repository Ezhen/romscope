import numpy as np
import pytest
from netCDF4 import Dataset
from datetime import datetime

from romscope.io.longterm_dynamics import (
    compute_depth_masks,
    compute_layer_thickness_weights,
    roms_time_to_datetime,
    SEASON_BY_MONTH,
    ROMS_TIME_ORIGIN,
    extract_longterm_dynamics,
)
from romscope.plot.longterm_dynamics import seasonal_mean_production


def test_depth_mask_convention():
    """shallow keeps h<=threshold, deep keeps h>=threshold -- matching
    the convention used consistently in Long-term-dynamics_Seasonal.py
    and Long-term-dynamics_Annual.py (the original
    Shallow_and_Deep.py script had pp_deep/pp_shallow swapped relative
    to this).
    """
    mask_rho = np.array([[1, 1, 0, 1]], dtype=float)
    h = np.array([[50, 300, 100, 150]], dtype=float)
    masks = compute_depth_masks(mask_rho, h, depth_threshold_m=150)

    assert masks.shallow[0, 0] == 1  # h=50, shallow
    assert np.isnan(masks.shallow[0, 1])  # h=300, excluded from shallow
    assert np.isnan(masks.shallow[0, 2])  # land
    assert masks.shallow[0, 3] == 1  # h=150, boundary, kept by shallow

    assert np.isnan(masks.deep[0, 0])  # h=50, excluded from deep
    assert masks.deep[0, 1] == 1  # h=300, deep
    assert np.isnan(masks.deep[0, 2])  # land
    assert masks.deep[0, 3] == 1  # h=150, boundary, kept by deep


def test_layer_thickness_weights_sum_to_one():
    cs_w = np.array([-1.0, -0.6, -0.3, -0.1, 0.0])
    h = np.array([[100.0]])
    csw, v = compute_layer_thickness_weights(cs_w, h)
    assert csw.sum() == pytest.approx(1.0)
    assert v.sum() == pytest.approx(100.0)  # sum of layer thicknesses == total depth


def test_roms_time_roundtrip():
    target = datetime(2020, 1, 15)
    seconds = (target - ROMS_TIME_ORIGIN).total_seconds()
    result = roms_time_to_datetime(seconds)
    assert result == target
    assert SEASON_BY_MONTH[result.month] == "Winter"


@pytest.fixture
def synthetic_longterm_files(tmp_path):
    ny, nx = 10, 10
    n_layers = 6
    h = np.full((ny, nx), 50.0)
    h[:, 5:] = 300.0  # half shallow, half deep
    mask_rho = np.ones((ny, nx))
    Cs_w = np.linspace(-1, 0, n_layers + 1)

    paths = {}
    for year in (2020,):
        n_time = 4
        ocean_time = np.array([
            (datetime(year, m, 15) - ROMS_TIME_ORIGIN).total_seconds()
            for m in (1, 4, 7, 10)
        ])
        dia = tmp_path / f"dia_{year}.nc"
        his = tmp_path / f"his_{year}.nc"
        avg = tmp_path / f"avg_{year}.nc"

        with Dataset(dia, "w", format="NETCDF4") as nc:
            nc.createDimension("s_rho", n_layers)
            nc.createDimension("s_w", n_layers + 1)
            nc.createDimension("eta_rho", ny)
            nc.createDimension("xi_rho", nx)
            nc.createDimension("ocean_time", n_time)
            nc.createVariable("Cs_w", "f8", ("s_w",))[:] = Cs_w
            nc.createVariable("h", "f8", ("eta_rho", "xi_rho"))[:] = h
            nc.createVariable("mask_rho", "f8", ("eta_rho", "xi_rho"))[:] = mask_rho
            nc.createVariable("ocean_time", "f8", ("ocean_time",))[:] = ocean_time
            nc.createVariable("P_Production", "f8", ("ocean_time", "s_rho", "eta_rho", "xi_rho"))[:] = (
                np.full((n_time, n_layers, ny, nx), 1e-4)
            )

        with Dataset(his, "w", format="NETCDF4") as nc:
            nc.createDimension("s_rho", n_layers)
            nc.createDimension("eta_rho", ny)
            nc.createDimension("xi_rho", nx)
            nc.createDimension("ocean_time", n_time)
            nc.createVariable("boxcon_04", "f8", ("ocean_time", "s_rho", "eta_rho", "xi_rho"))[:] = (
                np.full((n_time, n_layers, ny, nx), 1e-7)
            )

        with Dataset(avg, "w", format="NETCDF4") as nc:
            nc.createDimension("s_rho", n_layers)
            nc.createDimension("eta_rho", ny)
            nc.createDimension("xi_rho", nx)
            nc.createDimension("ocean_time", n_time)
            # shallow (xi<5) warmer and more variable, deep (xi>=5) cooler/stable
            temp = np.zeros((n_time, n_layers, ny, nx))
            for t in range(n_time):
                temp[t, :, :, :5] = 10.0 + t * 2  # shallow: varies a lot
                temp[t, :, :, 5:] = 8.0 + t * 0.2  # deep: varies little
            nc.createVariable("temp", "f8", ("ocean_time", "s_rho", "eta_rho", "xi_rho"))[:] = temp

        paths[year] = (str(dia), str(his), str(avg))
    return paths


def test_extract_longterm_dynamics_shallow_has_wider_temp_range(synthetic_longterm_files, tmp_path):
    dia, his, avg = synthetic_longterm_files[2020]
    series = extract_longterm_dynamics(
        years=[2020],
        path_template_dia=str(tmp_path / "dia_{year}.nc"),
        path_template_his=str(tmp_path / "his_{year}.nc"),
        path_template_avg=str(tmp_path / "avg_{year}.nc"),
    )
    shallow_range = series.temp_shallow.max() - series.temp_shallow.min()
    deep_range = series.temp_deep.max() - series.temp_deep.min()
    assert shallow_range > deep_range


def test_seasonal_mean_production_keys(synthetic_longterm_files, tmp_path):
    series = extract_longterm_dynamics(
        years=[2020],
        path_template_dia=str(tmp_path / "dia_{year}.nc"),
        path_template_his=str(tmp_path / "his_{year}.nc"),
        path_template_avg=str(tmp_path / "avg_{year}.nc"),
    )
    means = seasonal_mean_production(series)
    assert set(means.keys()) == {"Winter", "Spring", "Summer", "Autumn"}
    for season_vals in means.values():
        assert "shallow" in season_vals and "deep" in season_vals
