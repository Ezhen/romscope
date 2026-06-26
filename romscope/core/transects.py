"""
Volume transport across fixed grid transects.

Eight hardcoded transects through the CE2COAST North Sea grid (Dover
Strait, Noordwijk, North Sea North boundary, Skagerrak, and four
"additional" transects), each computed as a sum of
velocity x depth x along-transect cell width, in Sv (1e-6 scaling on
top of the original's already-applied 1e3 unit factor).

Refactored from `Transport_transections.py`. The transect index
ranges/slices are ported VERBATIM from the original script -- they
encode specific grid-cell geography for the CE2COAST_2006 grid that
isn't independently derivable from this code; if you ever regrid,
these indices must be re-derived by inspecting the new grid, not
reused.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from romscope.core.types import GridData

# Unit conversion: the original applies *5.01*1e3 to convert
# velocity(m/s) x depth(m) into a transport contribution scaled for
# summing into Sv after a further *1e-6. 5.01 km is presumably this
# grid's along-transect cell width/resolution (NOT independently
# verified here -- it's a property of the CE2COAST_2006 grid
# geometry, ported as a named constant rather than re-derived).
CELL_WIDTH_KM = 5.01
TRANSPORT_UNIT_SCALE = CELL_WIDTH_KM * 1e3  # -> m/s * m * m = m3/s contribution
SV_SCALE = 1e-6  # m3/s -> Sv


SEASON_MONTH_SLICES = {
    # NOTE: 'winter' here averages ONLY Jan+Dec (index 0, 11) -- the
    # original script's commented-out three-month version
    # (Jan+Feb+Dec) was replaced with a two-month version with no
    # explanation. This is a real, deliberate-looking change in the
    # source script, not an oversight -- preserved exactly, flagged
    # here so it isn't silently "fixed" back to three months by
    # someone assuming the romscope convention (which DOES use
    # Jan+Feb+Dec elsewhere, e.g. romscope.io.longterm_dynamics).
    "winter": (0, 11),
    "spring": (2, 3, 4),
    "summer": (5, 6, 7),
    "autumn": (8, 9, 10),
    "year": None,  # full year mean
}
SEASON_ORDER = ("winter", "spring", "summer", "autumn", "year")


def load_grid_with_bathymetry_and_angle(grid_file: str | Path) -> tuple[GridData, np.ndarray, np.ndarray]:
    """Load lon/lat/mask, bathymetry (h), and the curvilinear grid
    angle from a ROMS grid/history file.

    Returns
    -------
    (GridData, h, angle)
    """
    with Dataset(grid_file, "r") as nc:
        lon = np.asarray(nc.variables["lon_rho"][:])
        lat = np.asarray(nc.variables["lat_rho"][:])
        mask = np.asarray(nc.variables["mask_rho"][:])
        h = np.asarray(nc.variables["h"][:])
        angle = np.asarray(nc.variables["angle"][:])
    return GridData(lon=lon, lat=lat, mask=mask), h, angle


def seasonal_mean_uv(
    u_monthly: np.ndarray,
    v_monthly: np.ndarray,
    season: str,
    *,
    angle: np.ndarray | None = None,
    rotate: bool = True,
    rotation_sanity_clip: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the seasonal mean of u/v from 12 monthly entries, then
    optionally rotate from grid-relative to true eastward/northward
    components using the curvilinear grid angle.

    Parameters
    ----------
    u_monthly, v_monthly:
        Shape (12, eta, xi), Jan-Dec order.
    season:
        One of 'winter', 'spring', 'summer', 'autumn', 'year'. See
        ``SEASON_MONTH_SLICES`` -- note 'winter' is Jan+Dec only (2
        months), not the Jan+Feb+Dec (3 months) convention used
        elsewhere in romscope; this matches the original script's
        (undocumented, but deliberate-looking) choice.
    angle:
        Curvilinear grid angle (radians), required if ``rotate=True``.
    rotate:
        Apply the standard ROMS grid-angle rotation:
        u_new = u*cos(angle) - v*sin(angle),
        v_new = v*cos(angle) + u*sin(angle).
        Matches the original script's ``angle_turn=True`` (always on
        in the live code).
    rotation_sanity_clip:
        After rotation, values outside +-this range are set to NaN
        (matches the original's ``u[u<-50]=nan; u[u>50]=nan`` --
        these are velocity-times-nothing values still in m/s at this
        point, so +-50 m/s is a generous "this is clearly bad data"
        sanity bound, not a physically meaningful tidal/circulation
        speed limit).

    Returns
    -------
    (u, v) -- 2D seasonal mean (and optionally rotated) fields.

    Notes
    -----
    The original script has an unresolved, explicitly flagged
    question about sign convention at the point where rotated u/v are
    read for transect calculations (comment: "# PLUS OR MINUS ???").
    This function applies the rotation exactly as coded, with no sign
    flip -- if you find transport directions come out backwards for a
    given transect when checked against known circulation patterns,
    this is the first place to look, not a bug in the slicing logic
    below.
    """
    month_idx = SEASON_MONTH_SLICES[season]
    if month_idx is None:
        u = np.nanmean(u_monthly, axis=0)
        v = np.nanmean(v_monthly, axis=0)
    else:
        u = np.nanmean(u_monthly[list(month_idx)], axis=0)
        v = np.nanmean(v_monthly[list(month_idx)], axis=0)

    if rotate:
        if angle is None:
            raise ValueError("angle is required when rotate=True")
        u_new = u * np.cos(angle) - v * np.sin(angle)
        v_new = v * np.cos(angle) + u * np.sin(angle)
        u, v = u_new, v_new
        u = np.where((u < -rotation_sanity_clip) | (u > rotation_sanity_clip), np.nan, u)
        v = np.where((v < -rotation_sanity_clip) | (v > rotation_sanity_clip), np.nan, v)

    return u, v


def _diagonal_indices(i_start: int, j_start: int, n: int, i_step: int = 1, j_step: int = -1) -> tuple[np.ndarray, np.ndarray]:
    """Build (i, j) index arrays for a diagonal transect walk, e.g.
    the original's `[a+i, b-i] for i in range(n)` pattern."""
    i_idx = i_start + i_step * np.arange(n)
    j_idx = j_start + j_step * np.arange(n)
    return i_idx, j_idx


@dataclass
class TransectTransports:
    """Transport (Sv) across each named transect, for one (season)
    seasonal-mean u/v field."""

    dover: float
    noordwijk: float
    ns_north: float
    ns_north_outflow: float
    ns_skagerrak: float
    dogger_uk: float
    ijsselmeer_offshore: float
    denmark_offshore: float
    trench: dict[str, float]  # 3 candidate definitions, see compute_trench_transport


def _transport(component: np.ndarray, h: np.ndarray, i_idx, j_idx) -> float:
    """sum(component * h * TRANSPORT_UNIT_SCALE) at the given
    indices, converted to Sv."""
    contribution = component[i_idx, j_idx] * h[i_idx, j_idx] * TRANSPORT_UNIT_SCALE
    return float(np.round(np.nansum(contribution) * SV_SCALE, 3))


def compute_trench_transport(u: np.ndarray, v: np.ndarray, h: np.ndarray) -> dict[str, float]:
    """Compute the 'Trench' transect transport under all 3 candidate
    definitions found (commented out, in conflict) in the original
    script. Per Eugene: keep all 3 as named alternatives rather than
    picking one.

    Returns
    -------
    dict with keys 'candidate_1' (u, [192:232,169], explicitly marked
    "BAAAAD" in the source -- included only for completeness, NOT
    recommended), 'candidate_2' (u, [193:235,172]), 'candidate_3' (v,
    [193:235,172] -- the one actually left active/uncommented in the
    source script).
    """
    i1 = np.arange(192, 232)
    j1 = 169 - (i1 - 192)
    candidate_1 = _transport(u, h, i1, j1)

    i2 = np.arange(193, 235)
    j2 = 172 - (i2 - 193)
    candidate_2 = _transport(u, h, i2, j2)
    candidate_3 = _transport(v, h, i2, j2)  # same indices, v instead of u -- the active line

    return {
        "candidate_1_u_192_232_169_marked_bad_in_source": candidate_1,
        "candidate_2_u_193_235_172": candidate_2,
        "candidate_3_v_193_235_172_active_in_source": candidate_3,
    }


def compute_transect_transports(u: np.ndarray, v: np.ndarray, h: np.ndarray) -> TransectTransports:
    """Compute transport across all 8 named transects (plus the 3
    Trench candidates) for one seasonal-mean (u, v) field.

    Parameters
    ----------
    u, v:
        Output of ``seasonal_mean_uv`` (rotated, true east/north
        components).
    h:
        Bathymetry (2D, metres).

    Returns
    -------
    TransectTransports.
    """
    # Dover: the original script computes a 6-point diagonal walk
    # (u_uv_dover/v_uv_dover via a loop over [a+i, b-i]) but then
    # OVERWRITES v_uv_dover immediately afterward with a different,
    # straight-line slice (`v_uv[52, 68:80]`) before it's actually
    # summed into the reported `dover_` value -- the diagonal walk's
    # result is computed and discarded, genuine dead code in the
    # source. Ported here is only the straight-line slice that's
    # actually used.
    dover = _transport(v, h, np.full(12, 52), np.arange(68, 80))

    noordwijk = _transport(v, h, np.full(42, 79), np.arange(79, 121))

    ijsselmeer_offshore = _transport(u, h, np.arange(105, 151), np.full(46, 131))

    dogger_uk = _transport(u, h, np.full(35, 128), np.arange(50, 85))

    denmark_offshore = _transport(u, h, np.full(27, 187), np.arange(137, 164))

    # NS North: full v-sum (mixed sign) at eta=232, xi=26:128
    ns_north = _transport(v, h, np.full(102, 232), np.arange(26, 128))

    # NS North outflow: only the POSITIVE v contributions (the
    # original zeroes v_uv where v>0 to isolate negative/outflow, but
    # confusingly also builds v_uv_copy zeroing where v<0 -- the
    # variable actually used for `ns_north_outflow_` is the COPY with
    # negative values zeroed, i.e. it sums only positive v. Despite
    # being named "outflow", this sums the POSITIVE-v contributions;
    # whether "positive v" means outflow or inflow at this transect's
    # orientation depends on the grid's local angle convention, which
    # is exactly the unresolved "PLUS OR MINUS???" question -- ported
    # the arithmetic exactly, the inflow/outflow LABEL is not
    # independently verified here.
    v_positive_only = np.where(v < 0, 0, v)
    ns_north_outflow = _transport(v_positive_only, h, np.full(102, 232), np.arange(26, 128))

    ns_skagerrak = _transport(u, h, np.arange(225, 230), np.full(5, 24))

    trench = compute_trench_transport(u, v, h)

    return TransectTransports(
        dover=dover,
        noordwijk=noordwijk,
        ns_north=ns_north,
        ns_north_outflow=ns_north_outflow,
        ns_skagerrak=ns_skagerrak,
        dogger_uk=dogger_uk,
        ijsselmeer_offshore=ijsselmeer_offshore,
        denmark_offshore=denmark_offshore,
        trench=trench,
    )
