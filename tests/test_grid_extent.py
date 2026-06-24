import numpy as np
import pytest

from romscope.plot.grid_extent import (
    load_grid_with_depth,
    load_river_mouths,
    resolve_river_mouth_coords,
    DEFAULT_RIVER_MOUTHS_CSV,
    DEPTH_FLOOR_M,
)


def test_load_grid_with_depth(synthetic_grid_file):
    grid, depth_m = load_grid_with_depth(synthetic_grid_file)
    assert grid.lon.shape == depth_m.shape
    assert np.nanmin(depth_m) >= DEPTH_FLOOR_M
    assert np.isnan(depth_m[:, :3]).all()


def test_load_river_mouths_count_mismatch_raises(synthetic_river_file, tmp_path):
    bad_csv = tmp_path / "bad_river_metadata.csv"
    bad_csv.write_text("name,label_dx,label_dy\nA,0,0\nB,0,0\n")
    with pytest.raises(ValueError, match="River count mismatch"):
        load_river_mouths(synthetic_river_file, metadata_csv=bad_csv)


def test_resolve_river_mouth_coords_within_grid_extent(synthetic_grid_file, synthetic_river_file):
    grid, _ = load_grid_with_depth(synthetic_grid_file)
    rivers = load_river_mouths(synthetic_river_file, metadata_csv=DEFAULT_RIVER_MOUTHS_CSV)
    rivers = resolve_river_mouth_coords(rivers, grid)
    assert np.all(rivers.lon >= grid.lon.min()) and np.all(rivers.lon <= grid.lon.max())
    assert np.all(rivers.lat >= grid.lat.min()) and np.all(rivers.lat <= grid.lat.max())
