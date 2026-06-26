"""
Months-of-stratification climatology: how many quarterly samples
(out of 4: Feb/May/Aug/Nov) show a well-mixed water column at each
grid cell, plus a salinity-stratification boundary overlay.

Refactored from `Stratification_numlber_of_months.py`.

FIXED per Eugene's explicit instruction: the original looped over all
12 months but skipped only month index 1 (February) with no stated
reason (`if j != 1`), accumulating into an 11-month array. Eugene
confirmed the intended analysis uses exactly the same quarterly months
as the by-month MLD script (February, May, August, November) -- this
module now samples those 4 months specifically, not "every month
except February".
"""

from __future__ import annotations

import numpy as np

# Confirmed quarterly months, matching romscope.io.mld_by_month.
MONTH_INDICES = (1, 4, 7, 10)  # Feb, May, Aug, Nov (0-indexed)
N_SAMPLES = len(MONTH_INDICES)

MIXED_DEPTH_TOLERANCE_M = 1.0  # |MLD - full_depth| < this -> "mixed"
MIN_DEPTH_FOR_MIXING_CHECK_M = 2.0  # only check mixing in water deeper than this
SHALLOW_MLD_THRESHOLD_M = 1.0  # MLD < this -> also counted as "mixed"
PERMANENTLY_MIXED_DEPTH_LIMIT_M = 200.0  # cells deeper than this are excluded from the count entirely

SALINITY_DIFFERENCE_THRESHOLD = 0.15  # bottom-minus-surface salinity diff (psu) marking stratification
HIGH_SALINITY_EXCLUSION_THRESHOLD = 33.5  # mean surface salinity above this -> exclude from salinity overlay


def is_mixed(mld: np.ndarray, full_column_depth: np.ndarray) -> np.ndarray:
    """Boolean mask: True where the water column is considered
    well-mixed for one quarterly sample.

    A cell is "mixed" if either:
    - its MLD is within MIXED_DEPTH_TOLERANCE_M of the full column
      depth (and the column is deeper than MIN_DEPTH_FOR_MIXING_CHECK_M,
      to avoid flagging trivially shallow cells), OR
    - its MLD is shallower than SHALLOW_MLD_THRESHOLD_M (a near-zero
      MLD report, also treated as "mixed" -- matches the original's
      ``field_idx[(field<1)] = 1``).
    """
    near_full_depth = (np.abs(mld - full_column_depth) < MIXED_DEPTH_TOLERANCE_M) & (
        full_column_depth > MIN_DEPTH_FOR_MIXING_CHECK_M
    )
    near_zero_mld = mld < SHALLOW_MLD_THRESHOLD_M
    return near_full_depth | near_zero_mld


def months_of_stratification(
    mixed_flags_by_sample: np.ndarray,
    mask: np.ndarray,
    full_column_depth: np.ndarray,
) -> np.ndarray:
    """Count, per grid cell, how many of the N_SAMPLES quarterly
    samples show a mixed (non-stratified) water column.

    Parameters
    ----------
    mixed_flags_by_sample:
        3D boolean (or 0/1) array, shape (N_SAMPLES, eta, xi) -- one
        ``is_mixed`` result per quarterly sample.
    mask:
        2D land mask.
    full_column_depth:
        2D bathymetry (metres).

    Returns
    -------
    2D integer-valued count (0 to N_SAMPLES), NaN over land, and 0
    wherever ``full_column_depth > PERMANENTLY_MIXED_DEPTH_LIMIT_M``
    (deep cells are assumed never to fully mix, matching the
    original's ``month_count[h>200]=0``).
    """
    count = np.nanmean(mixed_flags_by_sample, axis=0) * N_SAMPLES
    count = np.where(mask == 0, np.nan, count)
    count = np.where(full_column_depth > PERMANENTLY_MIXED_DEPTH_LIMIT_M, 0, count)
    return count


def salinity_stratification_boundary(
    bottom_minus_surface_salinity_by_sample: np.ndarray,
    surface_salinity_by_sample: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Boolean (0/1) field marking where bottom-surface salinity
    difference indicates persistent stratification, excluding
    high-salinity (open-ocean-like) cells.

    Parameters
    ----------
    bottom_minus_surface_salinity_by_sample:
        3D array, shape (N_SAMPLES, eta, xi).
    surface_salinity_by_sample:
        3D array, shape (N_SAMPLES, eta, xi) -- used to compute the
        mean surface salinity for the high-salinity exclusion.
    mask:
        2D land mask.

    Returns
    -------
    2D field, 1.0 where salinity-stratified, 0.0 elsewhere, NaN over
    land.
    """
    mean_diff = np.nanmean(bottom_minus_surface_salinity_by_sample, axis=0)
    mean_surface_salinity = np.nanmean(surface_salinity_by_sample, axis=0)

    salt = np.where(mean_diff > SALINITY_DIFFERENCE_THRESHOLD, 1.0, 0.0)
    salt = np.where(mean_surface_salinity > HIGH_SALINITY_EXCLUSION_THRESHOLD, 0.0, salt)
    salt = np.where(mask == 0, np.nan, salt)
    return salt
