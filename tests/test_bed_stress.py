import numpy as np
import pytest

from romscope.core.bed_stress import (
    compute_seasonal_bed_stress,
    critical_erosion_stress,
    destagger_bottom_stress,
    mud_mass_fraction_pct,
    SEASON_ORDER,
)


def test_destagger_exact():
    bustr = np.full((4, 4), 3.0)
    bvstr = np.full((3, 5), 4.0)
    result = destagger_bottom_stress(bustr, bvstr)
    assert result.shape == (3, 4)
    assert np.allclose(result, 5.0)


def test_mud_mass_fraction_exact():
    mudmass = np.array([[[1.0]]])
    sandmass = np.array([[[1.0]]])
    frac = mud_mass_fraction_pct(mudmass, sandmass)
    expected = 100 * 2 / 3
    assert frac[0, 0] == pytest.approx(expected)


def test_critical_erosion_stress_exact():
    frac = np.array([66.666667])
    crit = critical_erosion_stress(frac)
    expected = 66.666667 * 0.0015 + 0.05
    assert crit[0] == pytest.approx(expected)


def test_no_phantom_zero_pollution_with_realistic_file_size():
    """Regression test for the original script's confirmed bug:
    w/idx were allocated at a fixed oversized length (365*4) regardless
    of the actual file length, so unfilled trailing rows (zeros,
    season index defaulting to 0/winter) polluted winter's mean/std
    whenever the real file had fewer than 1460 timesteps -- the normal
    case for one year of daily output. This is fixed here by sizing
    arrays exactly to len(months); confirm all four seasons come out
    similar in magnitude given uniform-magnitude random input (a large
    spread, especially winter being much lower, would indicate the bug
    has resurfaced).
    """
    n_time = 365
    eta_rho, xi_rho = 6, 7
    rng = np.random.default_rng(1)
    bustr_ts = rng.uniform(1.0, 2.0, size=(n_time, eta_rho, xi_rho - 1))
    bvstr_ts = rng.uniform(1.0, 2.0, size=(n_time, eta_rho - 1, xi_rho))
    mask = np.ones((eta_rho, xi_rho))
    months = np.array([((i // 30) % 12) + 1 for i in range(n_time)])

    result = compute_seasonal_bed_stress(bustr_ts, bvstr_ts, months, mask)

    means = [np.nanmean(result.mean[s]) for s in SEASON_ORDER]
    assert max(means) - min(means) < 0.3, (
        f"seasonal means should be similar given uniform-magnitude input, got {means} "
        f"-- a large spread (especially winter being much lower) would indicate the "
        f"phantom-zero-padding bug has resurfaced"
    )


def test_array_size_mismatch_raises():
    n_time = 10
    eta_rho, xi_rho = 4, 5
    bustr_ts = np.zeros((n_time, eta_rho, xi_rho - 1))
    bvstr_ts = np.zeros((n_time, eta_rho - 1, xi_rho))
    mask = np.ones((eta_rho, xi_rho))
    wrong_length_months = np.ones(5, dtype=int)  # deliberately mismatched length

    with pytest.raises(ValueError, match="must match exactly"):
        compute_seasonal_bed_stress(bustr_ts, bvstr_ts, wrong_length_months, mask)


def test_land_mask_applied():
    n_time = 30
    eta_rho, xi_rho = 4, 5
    bustr_ts = np.ones((n_time, eta_rho, xi_rho - 1))
    bvstr_ts = np.ones((n_time, eta_rho - 1, xi_rho))
    mask = np.ones((eta_rho, xi_rho))
    mask[0, 0] = 0
    months = np.full(n_time, 6)  # all summer

    result = compute_seasonal_bed_stress(bustr_ts, bvstr_ts, months, mask)
    assert np.isnan(result.mean["Summer"][0, 0])
