"""
Model-vs-satellite SST bias, by season, across multiple years.

Compares monthly ROMS surface temperature against satellite SST
(e.g. DMI Baltic L4), matching each model month to the satellite
observations actually falling within that calendar month/year --
determined dynamically from each file's own time coordinate, not by
a fixed index stride.

Refactored from `SST_bias_satellite_roms.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from romscope.core.time_coords import cf_time_to_datetimes
from romscope.core.types import GridData

SEASON_MONTHS = {
    "Winter": (1, 2, 12),
    "Spring": (3, 4, 5),
    "Summer": (6, 7, 8),
    "Autumn": (9, 10, 11),
}
SEASON_ORDER = ("Winter", "Spring", "Summer", "Autumn")

KELVIN_TO_CELSIUS_OFFSET = 273.15
# Values outside this range are treated as missing/invalid (matches
# the original script's `sst[sst>10]=nan; sst[sst<-10]=nan` applied
# to a BIAS field -- a +/-10 C bias is non-physical and indicates a
# bad cell, not a real signal).
BIAS_SANITY_RANGE_C = (-10.0, 10.0)


@dataclass
class SeasonalSSTBias:
    """Per-season mean ROMS-minus-satellite SST bias, domain-mapped."""

    bias: dict[str, np.ndarray]  # season -> 2D field (deg C)
    n_months_per_season: dict[str, int]  # how many (year, month) pairs contributed


def load_grid_from_avg_file(avg_file: str | Path) -> GridData:
    """Load lon/lat and the surface temperature's own missing-data
    mask from a ROMS AVG NetCDF file.

    Note: this uses the `temp` variable's own numpy masked-array
    `.mask` (True = invalid/missing data at that cell), NOT
    `mask_rho` -- this is the convention the original script used
    (`mask = nc.variables['temp'][0,-1,:,:].mask`), distinct from the
    land/water `mask_rho` convention used in other romscope modules.
    For surface fields the two usually coincide over land, but they
    are not the same mask and shouldn't be assumed interchangeable.
    """
    with Dataset(avg_file, "r") as nc:
        temp_surface = nc.variables["temp"][0, -1, :, :]
        mask = np.ma.getmaskarray(temp_surface) if np.ma.is_masked(temp_surface) else np.zeros_like(temp_surface, dtype=bool)
        lon = np.asarray(nc.variables["lon_rho"][:])
        lat = np.asarray(nc.variables["lat_rho"][:])
    return GridData(lon=lon, lat=lat, mask=mask)


def _select_satellite_days_for_month(
    sat_datetimes: list, target_year: int, target_month: int
) -> np.ndarray:
    """Return the integer indices of sat_datetimes whose (year, month)
    matches the target, instead of a fixed 30-day index stride."""
    return np.array([
        i for i, dt in enumerate(sat_datetimes)
        if dt.year == target_year and dt.month == target_month
    ])


def compute_seasonal_sst_bias(
    years: list[int],
    path_template_roms: str,
    path_template_satellite: str,
    *,
    grid: GridData | None = None,
    roms_time_variable: str = "ocean_time",
    satellite_time_variable: str = "time",
    satellite_sst_variable: str = "analysed_sst",
    satellite_temperature_in_kelvin: bool = True,
) -> SeasonalSSTBias:
    """Compute the mean ROMS-minus-satellite SST bias per season,
    across the given years.

    Parameters
    ----------
    years:
        Simulation years to include.
    path_template_roms:
        Format string with a ``{year}`` placeholder for the ROMS AVG
        NetCDF path. Must have monthly-resolution ``temp`` (top layer
        used as SST) and a CF-compliant time units attribute on
        ``roms_time_variable``.
    path_template_satellite:
        Format string with a ``{year}`` placeholder for the satellite
        SST NetCDF path (e.g. DMI Baltic L4). Must have a
        CF-compliant time units attribute on ``satellite_time_variable``.
    grid:
        Optional GridData with ``grid.mask`` (boolean, True = exclude)
        applied to every ROMS SST field before differencing -- pass
        the output of ``load_grid_from_avg_file`` to match the
        original script's masking convention (the surface temp
        field's own missing-data mask, not mask_rho). If not given,
        no masking is applied beyond whatever the source NetCDF
        already marks as missing.
    roms_time_variable, satellite_time_variable:
        Time variable names in each file.
    satellite_sst_variable:
        Satellite SST variable name.
    satellite_temperature_in_kelvin:
        If True, subtract 273.15 to convert to Celsius before
        comparing against ROMS (which is assumed already in Celsius).

    Returns
    -------
    SeasonalSSTBias with one 2D bias field per season, averaged across
    however many (year, month) pairs fell in that season and had at
    least one matching satellite day.

    Notes
    -----
    Unlike the original script's ``i*30:i*30+30`` fixed index window
    (an approximation of "this calendar month" from daily satellite
    data), this matches satellite days to the model month by actual
    date -- read dynamically from each file's own time units, so it's
    correct regardless of which year's satellite product (re-released
    yearly on CMEMS) or which ROMS run's time origin is used.

    Cells excluded by ``grid.mask`` become NaN on first contribution
    and stay NaN for every subsequent year/season accumulated into
    them (NaN + x = NaN) -- this matches the original script's
    behaviour and is correct as long as the mask represents a fixed
    land/invalid boundary that doesn't change between years.
    """
    bias_sum = {season: None for season in SEASON_ORDER}
    n_months = {season: 0 for season in SEASON_ORDER}

    for year in years:
        roms_path = path_template_roms.format(year=year)
        sat_path = path_template_satellite.format(year=year)

        with Dataset(roms_path, "r") as nc_roms, Dataset(sat_path, "r") as nc_sat:
            roms_units = nc_roms.variables[roms_time_variable].units
            roms_datetimes = cf_time_to_datetimes(nc_roms.variables[roms_time_variable][:], roms_units)

            sat_units = nc_sat.variables[satellite_time_variable].units
            sat_datetimes = cf_time_to_datetimes(nc_sat.variables[satellite_time_variable][:], sat_units)

            if bias_sum[SEASON_ORDER[0]] is None:
                shape = nc_roms.variables["temp"].shape[-2:]
                for season in SEASON_ORDER:
                    bias_sum[season] = np.zeros(shape)

            n_time = len(roms_datetimes)
            for i in range(n_time):
                dt = roms_datetimes[i]
                season = next(s for s, months in SEASON_MONTHS.items() if dt.month in months)

                sat_idx = _select_satellite_days_for_month(sat_datetimes, dt.year, dt.month)
                if len(sat_idx) == 0:
                    continue  # no matching satellite coverage for this model month

                sst_roms = np.array(nc_roms.variables["temp"][i, -1], dtype=float)
                if grid is not None and grid.mask is not None:
                    sst_roms = np.where(grid.mask, np.nan, sst_roms)

                sst_sat = np.nanmean(
                    np.asarray(nc_sat.variables[satellite_sst_variable][sat_idx], dtype=float), axis=0
                )
                if satellite_temperature_in_kelvin:
                    sst_sat = sst_sat - KELVIN_TO_CELSIUS_OFFSET

                bias_sum[season] += sst_roms - sst_sat
                n_months[season] += 1

    bias = {}
    for season in SEASON_ORDER:
        if n_months[season] == 0:
            bias[season] = np.full(bias_sum[season].shape, np.nan)
        else:
            bias[season] = bias_sum[season] / n_months[season]

    return SeasonalSSTBias(bias=bias, n_months_per_season=n_months)
