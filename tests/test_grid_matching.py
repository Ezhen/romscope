import numpy as np
import pytest

from romscope.core.types import GridData
from romscope.core.grid_matching import find_nearest_water_cells


@pytest.fixture
def coastal_grid():
    ny, nx = 20, 20
    lon_1d = np.linspace(0, 5, nx)
    lat_1d = np.linspace(50, 55, ny)
    lon2d, lat2d = np.meshgrid(lon_1d, lat_1d)
    mask = np.ones((ny, nx))
    mask[:, :5] = 0  # land strip on the west
    return GridData(lon=lon2d, lat=lat2d, mask=mask)


def test_find_nearest_water_cells_excludes_land(coastal_grid):
    # station sits at a longitude inside the land strip's range
    station_lon = np.array([1.3])
    station_lat = np.array([52.0])
    result = find_nearest_water_cells(station_lon, station_lat, coastal_grid, ["TEST"])
    matched_mask_value = coastal_grid.mask[result.eta_index[0], result.xi_index[0]]
    assert matched_mask_value == 1


def test_find_nearest_water_cells_multiple_stations(coastal_grid):
    names = ["A", "B", "C"]
    lon = np.array([1.0, 2.0, 4.5])
    lat = np.array([51.0, 53.0, 50.5])
    result = find_nearest_water_cells(lon, lat, coastal_grid, names)
    assert result.names == names
    assert len(result.eta_index) == 3
    for i in range(3):
        assert coastal_grid.mask[result.eta_index[i], result.xi_index[i]] == 1


def test_find_nearest_water_cells_requires_mask():
    grid_no_mask = GridData(lon=np.zeros((5, 5)), lat=np.zeros((5, 5)), mask=None)
    with pytest.raises(ValueError, match="grid.mask is None"):
        find_nearest_water_cells(np.array([0.0]), np.array([0.0]), grid_no_mask)
