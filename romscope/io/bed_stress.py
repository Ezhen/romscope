"""
io loader for seasonal bed stress and critical erosion stress.

Refactored from `Bed_stress.py`.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from romscope.core.bed_stress import (
    SeasonalBedStress,
    compute_seasonal_bed_stress,
    critical_erosion_stress,
    mud_mass_fraction_pct,
)
from romscope.core.types import GridData

# This run's ROMS time origin -- distinct from the 1993-01-01 origin
# used in several other modules (sst_bias, tides, currents,
# burial_efficiency). Confirmed genuinely different per the source
# script; do not consolidate.
ROMS_TIME_ORIGIN = datetime(1858, 11, 17, 0, 0, 0)


def load_grid(history_file: str | Path) -> GridData:
    """Load lon/lat/mask from a ROMS history file (full, un-trimmed
    shapes -- trimming for the destaggered bed-stress grid happens
    inside compute_seasonal_bed_stress)."""
    with Dataset(history_file, "r") as nc:
        lon = np.asarray(nc.variables["lon_rho"][:])
        lat = np.asarray(nc.variables["lat_rho"][:])
        mask = np.asarray(nc.variables["mask_rho"][:])
    return GridData(lon=lon, lat=lat, mask=mask)


def load_seasonal_bed_stress(
    history_file: str | Path,
    *,
    time_variable: str = "ocean_time",
    bustr_variable: str = "bustr",
    bvstr_variable: str = "bvstr",
) -> SeasonalBedStress:
    """Load the full bottom-stress timeseries and compute seasonal
    mean/std bed stress magnitude.

    Parameters
    ----------
    history_file:
        ROMS history NetCDF (daily or finer resolution) with
        ``bustr``/``bvstr`` and ``ocean_time``.
    time_variable, bustr_variable, bvstr_variable:
        Variable names.

    Returns
    -------
    SeasonalBedStress.
    """
    with Dataset(history_file, "r") as nc:
        time_values = np.asarray(nc.variables[time_variable][:])
        mask = np.asarray(nc.variables["mask_rho"][:])
        bustr_ts = np.asarray(nc.variables[bustr_variable][:])
        bvstr_ts = np.asarray(nc.variables[bvstr_variable][:])

    months = np.array([
        (ROMS_TIME_ORIGIN + timedelta(seconds=float(t))).month for t in time_values
    ])

    return compute_seasonal_bed_stress(bustr_ts, bvstr_ts, months, mask)


def load_critical_erosion_stress(
    restart_file: str | Path,
    *,
    mudmass_variable: str = "mudmass_01",
    sandmass_variable: str = "sandmass_01",
) -> np.ndarray:
    """Load bed sediment mass at the last time index and compute
    critical erosion stress.

    Parameters
    ----------
    restart_file:
        ROMS restart/history NetCDF with ``mudmass_01``/``sandmass_01``,
        dims [time, bed_layer, eta_rho, xi_rho].
    mudmass_variable, sandmass_variable:
        Variable names.

    Returns
    -------
    2D critical erosion stress (Pa), full (un-trimmed) grid shape.
    Trim with ``[:-1, :-1]`` yourself if combining with the
    destaggered bed-stress grid from ``load_seasonal_bed_stress``.
    """
    with Dataset(restart_file, "r") as nc:
        mudmass = np.asarray(nc.variables[mudmass_variable][-1])
        sandmass = np.asarray(nc.variables[sandmass_variable][-1])

    mud_frac = mud_mass_fraction_pct(mudmass, sandmass)
    return critical_erosion_stress(mud_frac)
