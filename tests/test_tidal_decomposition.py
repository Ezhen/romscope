import json

import numpy as np
import pytest

from romscope.core.tidal_decomposition import (
    M2_FIXED_INDEX,
    S2_FIXED_INDEX,
    _extract_m2_s2,
    check_record_length,
    decompose_grid_tides,
)


class _MockConstituent:
    def __init__(self, name):
        self.name = name


class _MockDecomposeResult:
    def __init__(self, model):
        self.model = model


def _mock_decompose_fn_factory(constituent_names, amplitudes, phases):
    constituents = [_MockConstituent(n) for n in constituent_names]

    def fn(series, times):
        base = float(np.nanmean(np.abs(series))) if len(series) else 0.0
        amp = np.array(amplitudes) + base
        return _MockDecomposeResult({
            "constituent": np.array(constituents),
            "amplitude": amp,
            "phase": np.array(phases),
        })
    return fn


def test_extract_m2_s2_index_and_name_agree_when_order_matches():
    fn = _mock_decompose_fn_factory(["Z0", "M2", "S2", "N2"], [0, 1.5, 0.8, 0.2], [0, 45, 90, 10])
    result = fn(np.zeros(10), list(range(10)))
    idx = _extract_m2_s2(result, lookup_mode="index")
    name = _extract_m2_s2(result, lookup_mode="name")
    assert idx == name


def test_extract_m2_s2_index_breaks_when_order_differs_name_does_not():
    """If M2/S2 were swapped in the decomposition's constituent
    order, fixed-index lookup would silently swap them too -- the
    documented risk of trusting M2_FIXED_INDEX/S2_FIXED_INDEX. Name
    lookup is immune to this."""
    fn = _mock_decompose_fn_factory(["Z0", "S2", "M2", "N2"], [0, 0.8, 1.5, 0.2], [0, 90, 45, 10])
    result = fn(np.zeros(10), list(range(10)))
    idx = _extract_m2_s2(result, lookup_mode="index")
    name = _extract_m2_s2(result, lookup_mode="name")
    assert idx != name
    assert name[0] == pytest.approx(1.5)  # name mode correctly finds M2 amplitude


def test_check_record_length_warns_for_original_script_case():
    with pytest.warns(UserWarning, match="M2 and S2"):
        check_record_length(74, 1.0)


def test_check_record_length_silent_for_long_record():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning becomes an error
        check_record_length(24 * 40, 1.0)  # should not warn


def test_decompose_grid_tides_masks_land():
    fn = _mock_decompose_fn_factory(["Z0", "M2", "S2", "N2"], [0, 1.0, 0.5, 0.1], [0, 45, 90, 10])
    mask = np.ones((4, 4))
    mask[0, 0] = 0
    zeta = np.random.default_rng(1).normal(size=(50, 4, 4))
    result = decompose_grid_tides(zeta, list(range(50)), mask, decompose_fn=fn, progress_every=0)
    assert np.isnan(result.m2_amplitude[0, 0])
    assert not np.isnan(result.m2_amplitude[1, 1])


def test_checkpoint_resume_skips_completed_cells(tmp_path):
    call_count = {"n": 0}

    def counting_fn(series, times):
        call_count["n"] += 1
        return _MockDecomposeResult({
            "constituent": np.array([_MockConstituent(n) for n in ["Z0", "M2", "S2"]]),
            "amplitude": np.array([0.0, 1.0, 0.5]),
            "phase": np.array([0.0, 45.0, 90.0]),
        })

    mask = np.ones((3, 3))
    zeta = np.zeros((10, 3, 3))
    checkpoint = tmp_path / "checkpoint.json"

    result1 = decompose_grid_tides(
        zeta, list(range(10)), mask, decompose_fn=counting_fn,
        checkpoint_path=checkpoint, checkpoint_every=2, progress_every=0,
    )
    calls_first = call_count["n"]
    assert calls_first == 9  # 3x3 all water

    result2 = decompose_grid_tides(
        zeta, list(range(10)), mask, decompose_fn=counting_fn,
        checkpoint_path=checkpoint, checkpoint_every=2, progress_every=0,
    )
    assert call_count["n"] == calls_first  # no new calls -- all skipped via checkpoint
    assert np.allclose(result1.m2_amplitude, result2.m2_amplitude, equal_nan=True)
