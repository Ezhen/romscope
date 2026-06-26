"""
Photic (euphotic) depth: CMEMS satellite-derived vs ROMS model.

Compares the CMEMS NWS biogeochemical product's euphotic depth
(``zeu``) against a ROMS-implemented photic depth diagnostic
(``Photic``), averaged into 3 seasonal buckets with an intentionally
asymmetric grouping: autumn+winter combined (5 months: Sep-Feb),
spring (Mar-May), summer (Jun-Aug) -- not the standard 4-season
convention used in other romscope modules.

Refactored from `Photic_depth.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

# Two distinct time origins -- CMEMS uses standard Unix epoch, this
# particular ROMS run uses 1993-01-01. Kept as separate named
# constants; do not consolidate, they are genuinely different runs'
# conventions.
CMEMS_TIME_ORIGIN = datetime(1970, 1, 1, 0, 0, 0)
ROMS_TIME_ORIGIN = datetime(1993, 1, 1, 0, 0, 0)

# Season bucketing: 4 calendar grain-groups mapped via `row % 3` into
# 3 final buckets. Row 0 (Sep,Oct,Nov) and row 3 (Jan,Feb,Dec) BOTH
# map to bucket index 0 ("autumn-winter") via the modulo -- this is a
# deliberate asymmetric 5/3/3-month grouping confirmed against the
# source script's logic, not a bug. Ported as an explicit dict rather
# than reproducing the row/modulo indirection, for clarity.
SEASON_MONTHS = {
    "autumn-winter": (9, 10, 11, 12, 1, 2),
    "spring": (3, 4, 5),
    "summer": (6, 7, 8),
}
SEASON_ORDER = ("autumn-winter", "spring", "summer")


def _month_to_season(month: int) -> str:
    for season, months in SEASON_MONTHS.items():
        if month in months:
            return season
    raise ValueError(f"Month {month} not found in any SEASON_MONTHS bucket")


@dataclass
class PhoticDepthComparison:
    """Seasonal mean photic/euphotic depth, CMEMS and ROMS, on their
    own (different) native grids."""

    cmems_lon: np.ndarray
    cmems_lat: np.ndarray
    cmems_zeu: dict[str, np.ndarray]  # season -> 2D field

    roms_lon: np.ndarray
    roms_lat: np.ndarray
    roms_photic: dict[str, np.ndarray]


def load_cmems_seasonal_zeu(
    cmems_file: str | Path,
    *,
    time_variable: str = "time",
    zeu_variable: str = "zeu",
    lon_variable: str = "longitude",
    lat_variable: str = "latitude",
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Load CMEMS euphotic depth and average into the 3 seasonal
    buckets.

    Parameters
    ----------
    cmems_file:
        CMEMS NWS BGC NetCDF (e.g. ``cmems_mod_nws_bgc_anfc_...``)
        with monthly ``zeu``, dims [time, lat, lon].
    time_variable, zeu_variable, lon_variable, lat_variable:
        Variable names.

    Returns
    -------
    (lon, lat, zeu_by_season) -- lon/lat are 1D (CMEMS native grid,
    not yet meshed); zeu_by_season maps season name -> 2D mean field.
    """
    with Dataset(cmems_file, "r") as nc:
        lon = np.asarray(nc.variables[lon_variable][:])
        lat = np.asarray(nc.variables[lat_variable][:])
        zeu_all = np.asarray(nc.variables[zeu_variable][:])
        time_values = np.asarray(nc.variables[time_variable][:])

        ny, nx = zeu_all.shape[-2:]
        zeu_sum = {season: np.zeros((ny, nx)) for season in SEASON_ORDER}
        count = {season: 0 for season in SEASON_ORDER}

        for i in range(len(time_values)):
            dt = CMEMS_TIME_ORIGIN + timedelta(seconds=float(time_values[i]))
            season = _month_to_season(dt.month)
            zeu_sum[season] += zeu_all[i]
            count[season] += 1

    zeu_by_season = {
        season: zeu_sum[season] / count[season] if count[season] > 0 else np.full((ny, nx), np.nan)
        for season in SEASON_ORDER
    }
    return lon, lat, zeu_by_season


def load_roms_seasonal_photic(
    history_file: str | Path,
    *,
    time_stride: int = 2,
    time_variable: str = "ocean_time",
    photic_variable: str = "Photic",
    lon_variable: str = "lon_rho",
    lat_variable: str = "lat_rho",
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Load ROMS photic depth and average into the 3 seasonal buckets.

    Parameters
    ----------
    history_file:
        ROMS DIA NetCDF with a ``Photic`` variable, dims
        [time, eta_rho, xi_rho].
    time_stride:
        Use every Nth timestep (default 2, matching the original
        script's ``[::2]`` -- presumably because this run's native
        output frequency is finer than CMEMS's monthly resolution and
        every-other-step was judged sufficient for a seasonal mean;
        not independently verified here).
    time_variable, photic_variable, lon_variable, lat_variable:
        Variable names.

    Returns
    -------
    (lon, lat, photic_by_season) -- lon/lat are 2D (ROMS curvilinear
    grid).
    """
    with Dataset(history_file, "r") as nc:
        lon = np.asarray(nc.variables[lon_variable][:])
        lat = np.asarray(nc.variables[lat_variable][:])
        time_values = np.asarray(nc.variables[time_variable][::time_stride])
        photic_all = np.asarray(nc.variables[photic_variable][::time_stride])

        ny, nx = photic_all.shape[-2:]
        photic_sum = {season: np.zeros((ny, nx)) for season in SEASON_ORDER}
        count = {season: 0 for season in SEASON_ORDER}

        for i in range(len(time_values)):
            dt = ROMS_TIME_ORIGIN + timedelta(seconds=float(time_values[i]))
            season = _month_to_season(dt.month)
            photic_sum[season] += photic_all[i]
            count[season] += 1

    photic_by_season = {}
    for season in SEASON_ORDER:
        if count[season] > 0:
            field = photic_sum[season] / count[season]
        else:
            field = np.full((ny, nx), np.nan)
        # matches the original's `algae[algae==0]=np.nan` applied to
        # the ROMS panel only (not the CMEMS panel) -- presumably
        # zero-valued cells are a land/no-data sentinel specific to
        # this ROMS diagnostic, not a real photic depth of zero.
        field = np.where(field == 0, np.nan, field)
        photic_by_season[season] = field

    return lon, lat, photic_by_season


def load_photic_depth_comparison(
    cmems_file: str | Path,
    roms_file: str | Path,
    **kwargs,
) -> PhoticDepthComparison:
    """Convenience wrapper loading both CMEMS and ROMS seasonal photic
    depth in one call.

    Extra keyword arguments are not split between the two loaders --
    call ``load_cmems_seasonal_zeu``/``load_roms_seasonal_photic``
    directly if you need to override their variable names
    independently.
    """
    cmems_lon, cmems_lat, cmems_zeu = load_cmems_seasonal_zeu(cmems_file)
    roms_lon, roms_lat, roms_photic = load_roms_seasonal_photic(roms_file)
    return PhoticDepthComparison(
        cmems_lon=cmems_lon, cmems_lat=cmems_lat, cmems_zeu=cmems_zeu,
        roms_lon=roms_lon, roms_lat=roms_lat, roms_photic=roms_photic,
    )
