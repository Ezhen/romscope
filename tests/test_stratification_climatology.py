import numpy as np
import pytest

from romscope.core.stratification_climatology import (
    MONTH_INDICES,
    is_mixed,
    months_of_stratification,
    salinity_stratification_boundary,
)


def test_quarterly_months_are_feb_may_aug_nov():
    """Regression test for the confirmed fix: the original script
    looped over all 12 months skipping only February (month index 1),
    accumulating 11 months -- not the intended quarterly Feb/May/Aug/
    Nov selection used elsewhere in this project's MLD analysis."""
    assert MONTH_INDICES == (1, 4, 7, 10)


def test_is_mixed_near_full_depth():
    mld = np.array([49.5])
    depth = np.array([50.0])
    assert is_mixed(mld, depth)[0] == True


def test_is_mixed_shallow_excluded_unless_near_zero_mld():
    mld = np.array([1.5])
    depth = np.array([1.6])
    assert is_mixed(mld, depth)[0] == False


def test_is_mixed_near_zero_mld():
    mld = np.array([0.5])
    depth = np.array([100.0])
    assert is_mixed(mld, depth)[0] == True


def test_months_of_stratification_exact_count():
    depth = np.array([[50.0]])
    mld_samples = np.array([[[49.5]], [[10.0]], [[49.8]], [[15.0]]])
    mixed_flags = np.array([is_mixed(mld_samples[s], depth) for s in range(4)])
    mask = np.array([[1]])

    count = months_of_stratification(mixed_flags, mask, depth)
    assert count[0, 0] == pytest.approx(2.0)


def test_deep_water_forced_to_zero():
    depth = np.array([[250.0]])
    mld_samples = np.array([[[49.5]], [[49.6]], [[49.8]], [[49.9]]])
    mixed_flags = np.array([is_mixed(mld_samples[s], depth) for s in range(4)])
    mask = np.array([[1]])

    count = months_of_stratification(mixed_flags, mask, depth)
    assert count[0, 0] == 0


def test_salinity_boundary_excludes_high_salinity_cells():
    bottom_minus_surface = np.full((4, 1, 1), 0.3)
    low_salinity = np.full((4, 1, 1), 28.0)
    high_salinity = np.full((4, 1, 1), 34.0)
    mask = np.array([[1]])

    salt_low = salinity_stratification_boundary(bottom_minus_surface, low_salinity, mask)
    salt_high = salinity_stratification_boundary(bottom_minus_surface, high_salinity, mask)

    assert salt_low[0, 0] == 1.0
    assert salt_high[0, 0] == 0.0
