"""
Residual (time-mean) barotropic current maps.

Computes seasonal or annual means of depth-averaged velocity
(ubar/vbar), for visualizing the mean circulation pattern -- distinct
from the tidal current modules, which extract oscillatory M2/S2
components via harmonic decomposition. This is just a time average,
no decomposition.

Refactored from `Residual_currents.py`. Per Eugene, the correct
variables for this analysis are the barotropic ubar/vbar (not the
depth-resolved u_eastward/v_northward at a fixed layer index, which
the original script's live code path used as an unfinished/exploratory
branch into bottom currents) -- this module is built around the
``retrieve_data``-style seasonal slicing applied to ubar/vbar.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from romscope.core.types import GridData

# Season -> 0-indexed month positions, assuming the source variable's
# time axis is exactly 12 monthly-averaged entries in calendar order
# (Jan=index 0 .. Dec=index 11). Matches the convention already used
# in romscope.io.oxic_remineralization and romscope.io.longterm_dynamics.
SEASON_MONTH_INDICES = {
    "Winter": (0, 1, 11),
    "Spring": (2, 3, 4),
    "Summer": (5, 6, 7),
    "Autumn": (8, 9, 10),
}
SEASON_ORDER = ("Winter", "Spring", "Summer", "Autumn", "Annual")

# Variable name fallbacks, in priority order -- the original script's
# try/except pattern tried 'ubar_eastward'/'vbar_northward' first,
# falling back to 'ubar_east'/'vbar_north' if that variable wasn't
# present in the file (different ROMS output configurations across
# runs apparently used different naming).
DEFAULT_U_VARIABLE_CANDIDATES = ("ubar_eastward", "ubar_east")
DEFAULT_V_VARIABLE_CANDIDATES = ("vbar_northward", "vbar_north")
DEFAULT_LON_VARIABLE_CANDIDATES = ("lon_rho", "longitude")
DEFAULT_LAT_VARIABLE_CANDIDATES = ("lat_rho", "latitude")
DEFAULT_MASK_VARIABLE_CANDIDATES = ("mask_rho", "mask")


def _first_present_variable(nc, candidates: tuple[str, ...]) -> str:
    """Return the first variable name from candidates that exists in
    the dataset, raising a clear error if none do (rather than a bare
    except swallowing the real problem, as the original script's
    try/except did)."""
    for name in candidates:
        if name in nc.variables:
            return name
    raise KeyError(
        f"None of the candidate variable names {candidates} were found "
        f"in this file. Available variables: {list(nc.variables.keys())}"
    )


def load_grid(history_file: str | Path) -> GridData:
    """Load lon/lat/mask from a ROMS (or compatible) NetCDF file,
    trying ROMS-native names first, then generic CF names."""
    with Dataset(history_file, "r") as nc:
        lon_var = _first_present_variable(nc, DEFAULT_LON_VARIABLE_CANDIDATES)
        lat_var = _first_present_variable(nc, DEFAULT_LAT_VARIABLE_CANDIDATES)
        mask_var = _first_present_variable(nc, DEFAULT_MASK_VARIABLE_CANDIDATES)
        lon = np.asarray(nc.variables[lon_var][:])
        lat = np.asarray(nc.variables[lat_var][:])
        mask = np.asarray(nc.variables[mask_var][:])
    return GridData(lon=lon, lat=lat, mask=mask)


@dataclass
class ResidualCurrentField:
    """Seasonal (and annual) mean barotropic velocity components."""

    u: dict[str, np.ndarray]  # season (or 'Annual') -> 2D field
    v: dict[str, np.ndarray]


def load_residual_currents(
    history_file: str | Path,
    *,
    u_variable_candidates: tuple[str, ...] = DEFAULT_U_VARIABLE_CANDIDATES,
    v_variable_candidates: tuple[str, ...] = DEFAULT_V_VARIABLE_CANDIDATES,
    seasons: tuple[str, ...] = SEASON_ORDER,
) -> ResidualCurrentField:
    """Compute seasonal (and annual) mean barotropic current
    components from a single monthly-resolution file.

    Parameters
    ----------
    history_file:
        ROMS (or compatible) NetCDF with monthly-averaged ubar/vbar
        (12 time entries, Jan-Dec) -- the original script's
        ``retrieve_data`` function assumed this directly, with no
        calendar verification; same assumption made here, but checked
        explicitly (raises if not exactly 12 entries).
    u_variable_candidates, v_variable_candidates:
        Variable name fallbacks tried in order (matches the original
        script's try/except naming-convention fallback).
    seasons:
        Which seasons (and/or 'Annual') to compute. Default: all 5.

    Returns
    -------
    ResidualCurrentField with one 2D field per requested season.
    """
    with Dataset(history_file, "r") as nc:
        u_var = _first_present_variable(nc, u_variable_candidates)
        v_var = _first_present_variable(nc, v_variable_candidates)

        n_time = nc.variables[u_var].shape[0]
        if n_time != 12:
            raise ValueError(
                f"Expected exactly 12 monthly entries in '{u_var}' to match "
                f"the hardcoded Jan-Dec season grouping, got {n_time}. "
                f"Re-check this file's time resolution before trusting "
                f"seasonal output."
            )

        u_monthly = np.asarray(nc.variables[u_var][:])
        v_monthly = np.asarray(nc.variables[v_var][:])

    u_out, v_out = {}, {}
    for season in seasons:
        if season == "Annual":
            u_out["Annual"] = np.mean(u_monthly, axis=0)
            v_out["Annual"] = np.mean(v_monthly, axis=0)
        else:
            month_idx = list(SEASON_MONTH_INDICES[season])
            u_out[season] = np.mean(u_monthly[month_idx], axis=0)
            v_out[season] = np.mean(v_monthly[month_idx], axis=0)

    return ResidualCurrentField(u=u_out, v=v_out)
