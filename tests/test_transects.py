import numpy as np
import pytest

from romscope.core.transects import (
    compute_transect_transports,
    compute_trench_transport,
    seasonal_mean_uv,
    SEASON_MONTH_SLICES,
    TRANSPORT_UNIT_SCALE,
    SV_SCALE,
)


def test_winter_uses_jan_dec_only_not_three_months():
    """Regression test for a deliberate-looking divergence from the
    romscope convention used elsewhere (longterm_dynamics,
    oxic_remineralization use Jan+Feb+Dec for winter) -- this script's
    'winter' slice is Jan+Dec only (2 months), per the source script's
    actual (uncommented) line."""
    assert SEASON_MONTH_SLICES["winter"] == (0, 11)


def test_seasonal_mean_uv_winter_two_month_average():
    u_monthly = np.arange(1, 13, dtype=float).reshape(12, 1, 1)
    v_monthly = np.zeros((12, 1, 1))
    angle = np.zeros((1, 1))
    u, v = seasonal_mean_uv(u_monthly, v_monthly, "winter", angle=angle, rotate=True)
    assert u[0, 0] == pytest.approx((1 + 12) / 2)


def test_rotation_90_degrees():
    """Clean check: rotating a pure-eastward unit vector by 90 degrees
    should produce a pure-northward unit vector."""
    u_monthly = np.ones((12, 1, 1))
    v_monthly = np.zeros((12, 1, 1))
    angle = np.full((1, 1), np.pi / 2)
    u, v = seasonal_mean_uv(u_monthly, v_monthly, "year", angle=angle, rotate=True)
    assert u[0, 0] == pytest.approx(0.0, abs=1e-9)
    assert v[0, 0] == pytest.approx(1.0)


def test_rotation_sanity_clip():
    """Values exceeding the sanity clip after rotation become NaN."""
    u_monthly = np.full((12, 1, 1), 1000.0)  # absurdly large -> should clip
    v_monthly = np.zeros((12, 1, 1))
    angle = np.zeros((1, 1))
    u, v = seasonal_mean_uv(u_monthly, v_monthly, "year", angle=angle, rotate=True, rotation_sanity_clip=50.0)
    assert np.isnan(u[0, 0])


def test_ns_north_outflow_sums_positive_v_only():
    ny, nx = 250, 180
    v = np.zeros((ny, nx))
    v[232, 26:77] = 1.0   # 51 positive cells
    v[232, 77:128] = -1.0  # 51 negative cells
    u = np.zeros((ny, nx))
    h = np.full((ny, nx), 100.0)

    result = compute_transect_transports(u, v, h)
    assert result.ns_north == pytest.approx(0.0, abs=1e-6)  # positive+negative cancel
    assert result.ns_north_outflow > 0  # only positive half counted


def test_trench_has_three_candidates():
    ny, nx = 250, 180
    u = np.random.default_rng(1).uniform(-0.2, 0.2, size=(ny, nx))
    v = np.random.default_rng(2).uniform(-0.2, 0.2, size=(ny, nx))
    h = np.full((ny, nx), 100.0)

    candidates = compute_trench_transport(u, v, h)
    assert len(candidates) == 3
    assert "candidate_3_v_193_235_172_active_in_source" in candidates


def test_all_transects_run_without_index_errors():
    ny, nx = 250, 180
    rng = np.random.default_rng(3)
    u = rng.uniform(-0.5, 0.5, size=(ny, nx))
    v = rng.uniform(-0.5, 0.5, size=(ny, nx))
    h = rng.uniform(20, 200, size=(ny, nx))

    result = compute_transect_transports(u, v, h)
    for attr in ("dover", "noordwijk", "ns_north", "ns_north_outflow",
                 "ns_skagerrak", "dogger_uk", "ijsselmeer_offshore", "denmark_offshore"):
        value = getattr(result, attr)
        assert isinstance(value, float)
        assert not np.isnan(value)


def test_unit_scale_constants():
    assert TRANSPORT_UNIT_SCALE == pytest.approx(5.01 * 1e3)
    assert SV_SCALE == 1e-6
