"""
Seasonal spatial maps of oxygen consumption (oxic remineralization).

Reads a monthly-resolution ROMS history variable (boxcon_03, oxygen
consumption), converts to a daily rate, and averages into the four
meteorological seasons.

Refactored from `Oxic_remineralization_spatial.py`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from romscope.core.types import GridData

SECONDS_PER_DAY = 86400.0

# Season -> the 0-indexed month positions averaged together, assuming
# the source variable's time axis is exactly 12 entries, Jan=index 0
# through Dec=index 11 (monthly-averaged output). This assumption is
# NOT verified against ocean_time/calendar metadata the way
# romscope.io.longterm_dynamics does -- the original script hardcodes
# these index groupings directly, so if a history file's time axis
# isn't exactly 12 monthly entries in calendar order, this will
# silently average the wrong months together. Confirm your file's
# time axis matches this assumption before trusting the output.
SEASON_MONTH_INDICES = {
    "Winter": (0, 1, 11),
    "Spring": (2, 3, 4),
    "Summer": (5, 6, 7),
    "Autumn": (8, 9, 10),
}
SEASON_ORDER = ("Winter", "Spring", "Summer", "Autumn")


def load_grid(grid_file: str | Path) -> GridData:
    """Load lon/lat/mask from a ROMS grid/history NetCDF file."""
    with Dataset(grid_file, "r") as nc:
        lon = np.asarray(nc.variables["lon_rho"][:])
        lat = np.asarray(nc.variables["lat_rho"][:])
        mask = np.asarray(nc.variables["mask_rho"][:])
    return GridData(lon=lon, lat=lat, mask=mask)


def load_seasonal_oxygen_consumption(
    history_file: str | Path,
    *,
    n_depth_layers: int = 23,
    variable: str = "boxcon_03",
) -> dict[str, np.ndarray]:
    """Load monthly oxygen consumption and average into the four
    meteorological seasons.

    Parameters
    ----------
    history_file:
        ROMS history NetCDF with a monthly-resolution ``boxcon_03``
        variable (dimensions [month, bed_layer, eta_rho, xi_rho]).
    n_depth_layers:
        Number of near-surface bed layers to sum over (matches the
        original script's ``[0:23]``).
    variable:
        Name of the oxygen consumption variable. The original script
        negates it (``-1 * boxcon_03``) -- the stored variable is
        apparently signed such that consumption appears negative, and
        this flips it positive for plotting as a flux magnitude.

    Returns
    -------
    dict mapping season name -> 2D array (eta, xi) of mean daily
    oxygen consumption (mmol O2 m-2 d-1) for that season.
    """
    with Dataset(history_file, "r") as nc:
        n_time = nc.variables[variable].shape[0]
        if n_time != 12:
            raise ValueError(
                f"Expected exactly 12 monthly entries in '{variable}' to "
                f"match the hardcoded Jan-Dec season grouping, got "
                f"{n_time}. Re-check this file's time resolution before "
                f"trusting seasonal output -- see SEASON_MONTH_INDICES "
                f"docstring."
            )

        monthly = np.empty((12,) + nc.variables[variable].shape[2:], dtype=float)
        for t in range(12):
            monthly[t] = np.nansum(-1.0 * nc.variables[variable][t, :n_depth_layers], axis=0) * SECONDS_PER_DAY

    seasonal = {}
    for season, month_indices in SEASON_MONTH_INDICES.items():
        seasonal[season] = np.mean([monthly[m] for m in month_indices], axis=0)

    return seasonal
