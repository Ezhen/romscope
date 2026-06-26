import numpy as np
import pytest

from romscope.core.chlorophyll import (
    chlorophyll_from_phytoplankton,
    light_scaling_factor,
    nutrient_limitation,
    vertically_integrated_mean,
)


def test_light_scaling_is_one_at_reference_latitude():
    assert light_scaling_factor(np.array([52.0]), 52.0)[0] == pytest.approx(1.0)


def test_light_scaling_decreases_toward_poles():
    low_lat = light_scaling_factor(np.array([10.0]), 52.0)[0]
    high_lat = light_scaling_factor(np.array([80.0]), 52.0)[0]
    assert low_lat > 1.0
    assert high_lat < 1.0


def test_nutrient_limitation_exact():
    assert nutrient_limitation(np.array([1.0]), half_saturation=1.0)[0] == pytest.approx(0.5)
    assert nutrient_limitation(np.array([0.0]), half_saturation=1.0)[0] == pytest.approx(0.0)


def test_chlorophyll_exact_at_reference_latitude():
    phyt = np.array([1.0])
    nutr = np.array([1.0])
    lat = np.array([52.0])
    chl = chlorophyll_from_phytoplankton(phyt, nutr, lat)
    expected = 1.0 * 62.0 * (0.05 * 0.5) * 1.0
    assert chl[0] == pytest.approx(expected)


def test_sanity_cap_fix_applies():
    """Regression test confirming the >40 cap actually works here,
    unlike the original scripts where `==` instead of `=` made the
    equivalent line a no-op."""
    phyt = np.array([1000.0])
    nutr = np.array([1.0])
    lat = np.array([52.0])
    chl = chlorophyll_from_phytoplankton(phyt, nutr, lat, sanity_cap=40.0)
    assert np.isnan(chl[0])


def test_sanity_cap_none_reproduces_original_uncapped_bug():
    phyt = np.array([1000.0])
    nutr = np.array([1.0])
    lat = np.array([52.0])
    chl = chlorophyll_from_phytoplankton(phyt, nutr, lat, sanity_cap=None)
    assert not np.isnan(chl[0])
    assert chl[0] > 40


def test_vertically_integrated_mean_uniform_layers():
    n_layers = 10
    cs_w = np.linspace(-1, 0, n_layers + 1)
    h = np.full((2, 2), 100.0)
    field = np.zeros((n_layers, 2, 2))
    for layer in range(n_layers):
        field[layer] = float(layer)

    result = vertically_integrated_mean(field, cs_w, h, n_bottom_layers=6)
    expected = np.mean([4, 5, 6, 7, 8, 9])
    assert result[0, 0] == pytest.approx(expected)
