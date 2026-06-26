"""
Thermocline depth (mixed layer depth proxy) detection from a vertical
density gradient profile.

Refactored from `Stratificationby_by_month.py`. The detection looks
for inflection points (local extrema of the gradient's own first
derivative) in the density gradient profile, keeping the deepest such
point whose corresponding depth falls in a plausible range -- a
heuristic, not a standard fixed-threshold MLD method; preserved as
designed, not replaced with a different algorithm.

Two confirmed bugs fixed here, both per Eugene's explicit sign-off:

1. The original computed the wave-run's density gradient as
   ``temp_wav[1:] - temp_nowav[0:-1]`` -- mixing variables from two
   different model runs into one difference, rather than the wave
   run's own vertical gradient (``temp_wav[1:] - temp_wav[0:-1]``).
   Fixed to use temp_wav consistently.
2. The fallback estimate (second-derivative extrema, used when the
   primary detection finds no qualifying extremum) was computed into
   a variable (``t_index``) that was never actually returned -- the
   function returned ``tindex``, which stayed at its default (0,
   i.e. the surface) whenever the primary loop didn't find a hit.
   Fixed so the fallback's result is actually used.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import argrelextrema

GRADIENT_THRESHOLD = 0.01  # density gradient magnitude considered "stratified"
SHALLOW_DEPTH_LIMIT_M = 150.0
DEEP_DEPTH_LIMIT_M = 10.0  # only used by the (unused-in-source-script) non-shallow variant


def _extrema_indices(arr: np.ndarray) -> list[int]:
    """Indices of local minima and maxima in a 1D array."""
    loc_min = argrelextrema(arr, np.less)[0]
    loc_max = argrelextrema(arr, np.greater)[0]
    return list(loc_min) + list(loc_max)


def detect_thermocline_index(
    density_gradient_profile: np.ndarray,
    depth_w_profile: np.ndarray,
    *,
    shallow_only: bool = True,
    gradient_threshold: float = GRADIENT_THRESHOLD,
) -> int:
    """Detect the thermocline/MLD index from a 1D vertical density
    gradient profile at one grid cell.

    Parameters
    ----------
    density_gradient_profile:
        1D array of |d(density)/d(depth)| values, one per sigma layer.
    depth_w_profile:
        1D array of w-point depths (metres, positive), same vertical
        ordering as ``density_gradient_profile``, used to sanity-check
        candidate thermocline depths.
    shallow_only:
        If True (default, matches the original's
        ``thermocline_upper_shallow`` -- the only variant actually
        called in the source script), candidate depths are accepted
        if ``< SHALLOW_DEPTH_LIMIT_M`` with an index offset of -1. If
        False (matches ``thermocline_upper``, computed in the source
        but never called), candidates need
        ``DEEP_DEPTH_LIMIT_M < depth < SHALLOW_DEPTH_LIMIT_M`` with an
        index offset of -2.
    gradient_threshold:
        Minimum gradient magnitude to consider the water column
        stratified at all (default 0.01, matching the original).

    Returns
    -------
    Integer index into the (layer) dimension corresponding to the
    detected thermocline/MLD. 0 (surface) if no stratification is
    detected.
    """
    above_threshold = np.where(density_gradient_profile > gradient_threshold)[0]
    if len(above_threshold) == 0:
        return 0

    depth_offset = 2
    index_offset = 1 if shallow_only else 2

    first_diff = density_gradient_profile[1:] - density_gradient_profile[:-1]
    extrema = _extrema_indices(first_diff)

    tindex = 0
    for k in extrema:
        depth_at_k = depth_w_profile[k - depth_offset]
        if shallow_only:
            in_range = depth_at_k < SHALLOW_DEPTH_LIMIT_M
        else:
            in_range = DEEP_DEPTH_LIMIT_M < depth_at_k < SHALLOW_DEPTH_LIMIT_M
        if in_range:
            tindex = k - index_offset

    if tindex == 0:
        second_diff = first_diff[1:] - first_diff[:-1]
        extrema2 = _extrema_indices(second_diff)
        if extrema2:
            fallback_offset = 3 if not shallow_only else 2
            tindex = extrema2[-1] - fallback_offset
            # NOTE: this fallback assignment is the FIX -- the original
            # computed an equivalent value into a same-purpose but
            # differently-named local variable that was never returned.

    return tindex
