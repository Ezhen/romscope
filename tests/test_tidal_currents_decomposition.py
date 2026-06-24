import numpy as np
import pytest

from romscope.core.tidal_decomposition import current_speed_from_uv, decompose_grid_tidal_currents


class _MockConstituent:
    def __init__(self, name):
        self.name = name


class _MockDecomposeResult:
    def __init__(self, model):
        self.model = model


def test_current_speed_from_uv_exact():
    assert current_speed_from_uv(3.0, 4.0) == 5.0
    assert current_speed_from_uv(0.0, 0.0) == 0.0
    assert current_speed_from_uv(1.0, 1.0) == pytest.approx(2 ** 0.5)


def _mock_decompose_fn(series, times):
    constituents = [_MockConstituent(n) for n in ["Z0", "M2", "S2", "N2"]]
    amplitude = np.array([0.0, 0.6, 0.2, 0.05])
    phase = np.array([0.0, 45.0, 90.0, 10.0])
    return _MockDecomposeResult({"constituent": np.array(constituents), "amplitude": amplitude, "phase": phase})


def test_decompose_grid_tidal_currents_exact_values():
    mask = np.ones((3, 3))
    n_time = 30
    u = np.zeros((n_time, 3, 3))
    v = np.zeros((n_time, 3, 3))

    expected_m2 = (0.6 ** 2 + 0.6 ** 2) ** 0.5
    expected_s2 = (0.2 ** 2 + 0.2 ** 2) ** 0.5

    result = decompose_grid_tidal_currents(
        u, v, list(range(n_time)), mask, decompose_fn=_mock_decompose_fn,
        compute_s2=True, progress_every=0,
    )
    assert result.m2_speed[1, 1] == pytest.approx(expected_m2)
    assert result.s2_speed[1, 1] == pytest.approx(expected_s2)


def test_decompose_grid_tidal_currents_s2_none_by_default():
    mask = np.ones((2, 2))
    u = np.zeros((10, 2, 2))
    v = np.zeros((10, 2, 2))
    result = decompose_grid_tidal_currents(
        u, v, list(range(10)), mask, decompose_fn=_mock_decompose_fn, progress_every=0,
    )
    assert result.s2_speed is None


def test_decompose_grid_tidal_currents_masks_land():
    mask = np.ones((3, 3))
    mask[0, 0] = 0
    u = np.zeros((10, 3, 3))
    v = np.zeros((10, 3, 3))
    result = decompose_grid_tidal_currents(
        u, v, list(range(10)), mask, decompose_fn=_mock_decompose_fn, progress_every=0,
    )
    assert np.isnan(result.m2_speed[0, 0])
    assert not np.isnan(result.m2_speed[1, 1])


def test_checkpoint_resume_for_currents(tmp_path):
    call_count = {"n": 0}

    def counting_fn(series, times):
        call_count["n"] += 1
        return _mock_decompose_fn(series, times)

    mask = np.ones((3, 3))
    u = np.zeros((10, 3, 3))
    v = np.zeros((10, 3, 3))
    checkpoint = tmp_path / "checkpoint.json"

    result1 = decompose_grid_tidal_currents(
        u, v, list(range(10)), mask, decompose_fn=counting_fn,
        checkpoint_path=checkpoint, checkpoint_every=2, progress_every=0,
    )
    calls_first = call_count["n"]
    assert calls_first == 18  # 9 cells x 2 components (u, v)

    result2 = decompose_grid_tidal_currents(
        u, v, list(range(10)), mask, decompose_fn=counting_fn,
        checkpoint_path=checkpoint, checkpoint_every=2, progress_every=0,
    )
    assert call_count["n"] == calls_first  # all skipped via checkpoint
    assert np.allclose(result1.m2_speed, result2.m2_speed, equal_nan=True)
