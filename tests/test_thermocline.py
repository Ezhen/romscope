import numpy as np
import pytest

from romscope.core.thermocline import detect_thermocline_index


def test_detects_clear_thermocline():
    n = 30
    grad = np.full(n, 0.001)
    grad[8:13] = np.linspace(0.005, 0.03, 5)
    grad[13:18] = np.linspace(0.03, 0.005, 5)
    depth_w = np.linspace(0, 200, n + 1)[:n]

    tindex = detect_thermocline_index(grad, depth_w, shallow_only=True)
    assert 5 <= tindex <= 20


def test_returns_zero_when_never_stratified():
    grad = np.full(30, 0.001)
    depth_w = np.linspace(0, 200, 31)[:30]
    assert detect_thermocline_index(grad, depth_w) == 0


def test_fallback_fix_produces_nonzero_when_primary_detection_fails():
    """Regression test for the confirmed bug: the original computed a
    fallback estimate into a variable that was never returned, so
    tindex silently stayed 0 (surface) whenever the primary loop's
    in-range check failed for every candidate extremum. This
    constructs exactly that scenario (all candidate depths >150m) and
    confirms the FIXED version produces a nonzero (fallback) result.
    """
    n = 40
    grad = np.full(n, 0.02)
    grad += 0.01 * np.sin(np.linspace(0, 20 * np.pi, n))
    depth_w = np.linspace(160, 400, n + 1)[:n]

    result = detect_thermocline_index(grad, depth_w, shallow_only=True)
    assert result != 0, (
        "fallback should have produced a nonzero index when no primary candidate "
        "fell within the valid depth range -- a result of 0 would indicate the "
        "original dead-fallback bug has resurfaced"
    )
