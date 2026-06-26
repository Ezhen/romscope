"""
Seasonal chlorophyll: CMEMS satellite product vs ROMS model.

Refactored from `chlorophyll_roms_only.py` / `chlorophyll_cmems.py`.
Both source scripts share the same season bucketing and the same
phytoplankton-derived chlorophyll calculation; this module
consolidates the CMEMS and ROMS loading paths into one clean pair of
functions.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from romscope.core.chlorophyll import chlorophyll_from_phytoplankton
from romscope.core.types import GridData

CMEMS_TIME_ORIGIN = datetime(1900, 1, 1, 0, 0, 0)

# Season bucketing via month-number list membership (a different
# mechanism from Photic_depth.py's row%3 trick, but the same
# conceptual 3-bucket result: autumn-winter is 6 months here --
# Jan,Feb,Sep,Oct,Nov,Dec -- vs Photic_depth's 6-month
# Sep-Feb grouping; the two scripts independently arrived at the same
# month SET for "autumn-winter", just expressed differently).
SEASON_MONTHS = {
    "autumn-winter": (1, 2, 9, 10, 11, 12),
    "spring": (3, 4, 5),
    "summer": (6, 7, 8),
}
SEASON_ORDER = ("autumn-winter", "spring", "summer")


def _month_in_season(month: int, season: str) -> bool:
    return month in SEASON_MONTHS[season]


def load_cmems_seasonal_chlorophyll(
    cmems_file: str | Path,
    *,
    time_variable: str = "time",
    chl_variable: str = "CHL",
    lon_variable: str = "lon",
    lat_variable: str = "lat",
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Load CMEMS satellite chlorophyll and average into the 3
    seasonal buckets.

    Parameters
    ----------
    cmems_file:
        CMEMS chlorophyll NetCDF (e.g. ``cmems_chl_sat_2006.nc``) with
        12 monthly entries, dims [time, lat, lon].
    time_variable, chl_variable, lon_variable, lat_variable:
        Variable names.

    Returns
    -------
    (lon, lat, chl_by_season) -- lon/lat 1D (CMEMS native grid, not
    yet meshed); chl_by_season maps season -> 2D mean field, with
    negative values (the original's ``chl_cm0[chl_cm0<0]=nan``) set
    to NaN.
    """
    with Dataset(cmems_file, "r") as nc:
        lon = np.asarray(nc.variables[lon_variable][:])
        lat = np.asarray(nc.variables[lat_variable][:])
        chl_all = np.asarray(nc.variables[chl_variable][:])
        n_time = chl_all.shape[0]
        if n_time != 12:
            raise ValueError(
                f"Expected exactly 12 monthly entries in '{chl_variable}', got {n_time}."
            )

    chl_by_season = {}
    for season in SEASON_ORDER:
        month_idx = [i for i in range(12) if _month_in_season(i + 1, season)]
        chl_mean = np.mean(chl_all[month_idx], axis=0)
        chl_mean = np.where(chl_mean < 0, np.nan, chl_mean)
        chl_by_season[season] = chl_mean

    return lon, lat, chl_by_season


def load_roms_grid(history_file: str | Path) -> GridData:
    """Load lon/lat/mask from a ROMS history file."""
    with Dataset(history_file, "r") as nc:
        lon = np.asarray(nc.variables["lon_rho"][:])
        lat = np.asarray(nc.variables["lat_rho"][:])
        mask = np.asarray(nc.variables["mask_rho"][:])
    return GridData(lon=lon, lat=lat, mask=mask)


def _roms_time_units_to_datetimes(nc, time_variable: str) -> list[datetime]:
    """Parse the ROMS time units attribute dynamically (matches the
    pattern in romscope.core.time_coords, reimplemented minimally here
    to avoid a cross-module dependency for this one use)."""
    units = nc.variables[time_variable].units.split()
    origin_parts = units[2].split("-")
    origin = datetime(int(origin_parts[0]), int(origin_parts[1]), int(origin_parts[2]))
    time_values = np.asarray(nc.variables[time_variable][:])
    return [origin + timedelta(seconds=float(v)) for v in time_values]


def load_roms_seasonal_chlorophyll(
    history_file: str | Path,
    *,
    time_variable: str = "ocean_time",
    phytoplankton_variable: str = "phytoplankton",
    nutrient_variable: str = "NO3",
    reference_latitude_deg: float = 52.0,
    sanity_cap: float | None = 40.0,
) -> dict[str, np.ndarray]:
    """Compute seasonal mean ROMS chlorophyll, derived from surface
    phytoplankton via ``chlorophyll_from_phytoplankton`` (the shared
    method from both source scripts).

    Parameters
    ----------
    history_file:
        ROMS AVG NetCDF with monthly (or finer) ``phytoplankton``,
        ``NO3`` (surface layer, index -1 used), ``lat_rho``, and a
        CF-style time units attribute on ``time_variable``.
    reference_latitude_deg:
        Passed through to ``chlorophyll_from_phytoplankton``.
    sanity_cap:
        Passed through to ``chlorophyll_from_phytoplankton`` -- default
        40.0 applies the FIXED capping behaviour (the original script's
        equivalent line was a no-op due to a `==`/`=` typo). Pass
        ``None`` to reproduce the original's actual (uncapped) output
        exactly.

    Returns
    -------
    dict mapping season -> 2D mean chlorophyll field.

    Notes
    -----
    Two confirmed deviations from the original script, both per
    Eugene's explicit sign-off:

    1. The `>40` sanity cap actually executes here (the original had
       `chl_sp0[chl_sp0>40] == np.nan`, a no-op due to `==` instead of
       `=`).
    2. Seasonal averaging excludes only the capped timestep AT THE
       SPECIFIC CELL it occurred in, using a per-cell valid-count
       divisor, rather than the original's single scalar divisor
       (`k0`) applied uniformly across the whole field. With the cap
       now actually firing, a scalar divisor would dilute every capped
       cell's mean toward zero (since a NaN's contribution would still
       count toward k0 if naively summed) -- the per-cell divisor
       avoids that, excluding only the genuinely invalid
       (cell, timestep) pairs.
    """
    with Dataset(history_file, "r") as nc:
        lat_rho = np.asarray(nc.variables["lat_rho"][:])
        datetimes = _roms_time_units_to_datetimes(nc, time_variable)

        chl_sum = {season: np.zeros(lat_rho.shape) for season in SEASON_ORDER}
        # Per-cell valid-timestep counts (not a single scalar count),
        # since a sanity-capped cell in one timestep shouldn't be
        # excluded from the season at every OTHER cell too -- using a
        # single scalar count (as an earlier draft of this function
        # did, via nan_to_num before summing) would silently bias
        # capped cells toward zero instead of properly excluding just
        # that one bad timestep's contribution at that one cell.
        valid_count = {season: np.zeros(lat_rho.shape) for season in SEASON_ORDER}

        for i, dt in enumerate(datetimes):
            season = next((s for s in SEASON_ORDER if _month_in_season(dt.month, s)), None)
            if season is None:
                continue

            nutr = np.asarray(nc.variables[nutrient_variable][i, -1])
            phyt = np.asarray(nc.variables[phytoplankton_variable][i, -1])

            chl_step = chlorophyll_from_phytoplankton(
                phyt, nutr, lat_rho,
                reference_latitude_deg=reference_latitude_deg,
                sanity_cap=sanity_cap,
            )
            is_valid = ~np.isnan(chl_step)
            chl_sum[season] = chl_sum[season] + np.where(is_valid, chl_step, 0.0)
            valid_count[season] = valid_count[season] + is_valid

    chl_by_season = {}
    for season in SEASON_ORDER:
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_field = chl_sum[season] / valid_count[season]
        mean_field = np.where(valid_count[season] == 0, np.nan, mean_field)
        chl_by_season[season] = mean_field

    return chl_by_season
