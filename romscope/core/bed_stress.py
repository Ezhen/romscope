"""
Bed shear stress: seasonal mean/std magnitude, and critical erosion
stress (mud-fraction dependent).

Refactored from `Bed_stress.py`.

Fixes a confirmed bug in the original: ``w``/``idx`` (per-timestep
stress magnitude and season index) were allocated oversized
(``365*4`` rows) regardless of the actual file's time length. Any
unfilled trailing rows default to zero (numpy's default fill value)
with season index 0 (winter), so if the file has fewer than 1460
timesteps -- the normal case for a single year of daily output --
thousands of phantom all-zero rows get averaged into the winter
bucket alongside the real data, making winter's mean/std almost
entirely an artefact of the padding rather than real bed stress.
Confirmed via direct simulation during development (92 real rows vs.
1096 phantom rows for a realistic 365-day file) and fixed per
Eugene's explicit sign-off: arrays are now sized exactly to the
file's actual time length.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SEASON_MONTHS = {
    "Winter": (1, 2, 12),
    "Spring": (3, 4, 5),
    "Summer": (6, 7, 8),
    "Autumn": (9, 10, 11),
}
SEASON_ORDER = ("Winter", "Spring", "Summer", "Autumn")

# Mud-mass-fraction-dependent critical erosion stress, linear fit:
# stress_crit = MUD_FRACTION_SLOPE * mud_fraction_pct + MUD_FRACTION_INTERCEPT.
# Ported as named constants from the original's
# `av*0.0015 + 0.05` -- this is a model/sediment-specific calibration,
# not a universal sediment-physics constant; confirm against your
# sediment module's actual erosion parameterisation before trusting
# this for anything beyond a rough diagnostic.
MUD_FRACTION_SLOPE = 0.0015
MUD_FRACTION_INTERCEPT = 0.05

# Same two-identical-mud-sediment-class convention documented in
# romscope.io.roms.load_mud_fraction, here applied to mass (mudmass_01/
# sandmass_01) rather than the bed-fraction tracer (mudfrac_01).
N_MUD_CLASSES = 2


def mud_mass_fraction_pct(mudmass_01: np.ndarray, sandmass_01: np.ndarray) -> np.ndarray:
    """Mud mass fraction (%) from bed sediment mass, summed over all
    bed layers.

    Parameters
    ----------
    mudmass_01:
        Mud mass per bed layer, shape (n_layers, eta, xi) -- typically
        the LAST time index's value, i.e. ``mudmass_01[-1, :]``.
    sandmass_01:
        Sand mass per bed layer, same shape.

    Returns
    -------
    2D mud mass fraction, percent.
    """
    total_mud = np.nansum(mudmass_01 * N_MUD_CLASSES, axis=0)
    total_sand = np.nansum(sandmass_01, axis=0)
    return 100.0 * total_mud / (total_mud + total_sand)


def critical_erosion_stress(mud_fraction_pct: np.ndarray) -> np.ndarray:
    """Critical erosion stress (Pa) as a linear function of mud mass
    fraction (%)."""
    return mud_fraction_pct * MUD_FRACTION_SLOPE + MUD_FRACTION_INTERCEPT


def destagger_bottom_stress(bustr: np.ndarray, bvstr: np.ndarray) -> np.ndarray:
    """Combine staggered-grid bottom stress components into a single
    common-grid magnitude.

    ROMS bustr/bvstr live on the u/v (C-grid) staggered points; this
    trims both to a shared (eta_rho-1, xi_rho-1) grid before combining
    -- the same trim the original script applies (``bustr[0:-1,:]``,
    ``bvstr[:,0:-1]``), and the reason lon/lat/mask are sliced
    ``[0:-1,0:-1]`` everywhere else in that script too.

    Parameters
    ----------
    bustr, bvstr:
        2D bottom stress components for one timestep, full
        (un-trimmed) ROMS shapes.

    Returns
    -------
    2D stress magnitude on the common (eta_rho-1, xi_rho-1) grid.
    """
    u = bustr[:-1, :]
    v = bvstr[:, :-1]
    return np.sqrt(u**2 + v**2)


@dataclass
class SeasonalBedStress:
    """Seasonal mean and std of bed stress magnitude, domain-mapped."""

    mean: dict[str, np.ndarray]
    std: dict[str, np.ndarray]


def compute_seasonal_bed_stress(
    bustr_timeseries: np.ndarray,
    bvstr_timeseries: np.ndarray,
    months: np.ndarray,
    mask: np.ndarray,
) -> SeasonalBedStress:
    """Compute seasonal mean and std of bed stress magnitude from a
    full timeseries.

    Parameters
    ----------
    bustr_timeseries, bvstr_timeseries:
        3D arrays, shape (n_time, eta_rho, xi_u) and
        (n_time, eta_v, xi_rho) respectively (full, un-trimmed ROMS
        staggered shapes).
    months:
        1D array of calendar months (1-12), length n_time, one per
        timestep -- determines season bucketing.
    mask:
        2D land mask (mask_rho), full (un-trimmed) shape; will be
        trimmed to match the destaggered grid internally.

    Returns
    -------
    SeasonalBedStress with one 2D mean and std field per season.

    Notes
    -----
    Unlike the original script, arrays here are sized to the ACTUAL
    number of timesteps (``len(months)``), not an oversized fixed
    allocation -- see module docstring for why that mattered.
    """
    n_time = len(months)
    if bustr_timeseries.shape[0] != n_time or bvstr_timeseries.shape[0] != n_time:
        raise ValueError(
            f"months has length {n_time} but bustr/bvstr timeseries have "
            f"{bustr_timeseries.shape[0]}/{bvstr_timeseries.shape[0]} timesteps -- "
            f"these must match exactly."
        )

    mask_trimmed = mask[:-1, :-1]
    eta_t, xi_t = mask_trimmed.shape

    w = np.empty((n_time, eta_t, xi_t))
    for i in range(n_time):
        w[i] = destagger_bottom_stress(bustr_timeseries[i], bvstr_timeseries[i])

    season_idx = np.array([
        next(s_i for s_i, (s, months_in_s) in enumerate(SEASON_MONTHS.items()) if m in months_in_s)
        for m in months
    ])

    mean_by_season, std_by_season = {}, {}
    for s_i, season in enumerate(SEASON_ORDER):
        sel = season_idx == s_i
        mean_field = np.nanmean(w[sel], axis=0)
        std_field = np.nanstd(w[sel], axis=0)
        mean_field = np.where(mask_trimmed == 0, np.nan, mean_field)
        std_field = np.where(mask_trimmed == 0, np.nan, std_field)
        mean_by_season[season] = mean_field
        std_by_season[season] = std_field

    return SeasonalBedStress(mean=mean_by_season, std=std_by_season)
