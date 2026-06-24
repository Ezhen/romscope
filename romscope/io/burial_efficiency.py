"""
Seasonal (and annual) carbon burial efficiency maps.

Burial efficiency here is defined as the ratio of long-term carbon
storage (boxcon_04, summed over the water column) to gross oxic
remineralization flux (carrem_01 + carrem_02, summed over the water
column), averaged across years and the months belonging to each
season.

Refactored from `Carbon_storage_by_season.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from romscope.core.types import GridData

# This script's ROMS run uses a DIFFERENT time origin than
# romscope.io.longterm_dynamics (1858-11-17) -- confirmed distinct,
# not a typo. Do not consolidate these into a single shared constant;
# they reflect different model configurations.
ROMS_TIME_ORIGIN = datetime(1993, 1, 1, 0, 0, 0)

SEASON_MONTHS = {
    "Winter": (1, 2, 12),
    "Spring": (3, 4, 5),
    "Summer": (6, 7, 8),
    "Autumn": (9, 10, 11),
}
SEASON_ORDER = ("Winter", "Spring", "Summer", "Autumn")
MONTHS_PER_SEASON = 3


def roms_time_to_datetime(seconds_since_origin: float) -> datetime:
    """Convert this run's ocean_time value to a datetime."""
    return ROMS_TIME_ORIGIN + timedelta(seconds=float(seconds_since_origin))


def load_grid(history_file: str | Path) -> GridData:
    """Load lon/lat/mask from a ROMS history NetCDF file.

    The original script re-read these every year inside its main loop
    (redundant, since they don't change run-to-run for the same grid)
    -- loaded once here instead.
    """
    with Dataset(history_file, "r") as nc:
        lon = np.asarray(nc.variables["lon_rho"][:])
        lat = np.asarray(nc.variables["lat_rho"][:])
        mask = np.asarray(nc.variables["mask_rho"][:])
    return GridData(lon=lon, lat=lat, mask=mask)


@dataclass
class SeasonalBurialFields:
    """Per-season (and annual) carbon storage, oxic flux, and burial
    efficiency, domain-mapped (2D)."""

    storage: dict[str, np.ndarray]  # season (or 'Annual') -> 2D field
    flux: dict[str, np.ndarray]
    burial_efficiency: dict[str, np.ndarray]


def extract_seasonal_burial_fields(
    years: list[int],
    path_template_his: str,
    path_template_avg: str,
    *,
    storage_variable: str = "boxcon_04",
    oxic_flux_variables: tuple[str, str] = ("carrem_01", "carrem_02"),
    include_annual: bool = True,
) -> SeasonalBurialFields:
    """Extract domain-mapped carbon storage and oxic flux, averaged
    per season (and optionally annually) across the given years.

    Parameters
    ----------
    years:
        Simulation years to include.
    path_template_his:
        Format string with a ``{year}`` placeholder for the HIS
        (history) NetCDF path, containing ``storage_variable`` and
        ``oxic_flux_variables``.
    path_template_avg:
        Format string with a ``{year}`` placeholder for the AVG
        (averages) NetCDF path. Opened for parity with the original
        script (which reads surface temperature from it per
        timestep), but that per-timestep temperature isn't part of
        the returned burial fields here -- include it explicitly if
        you need it for a different analysis.
    storage_variable:
        Carbon storage variable name (default 'boxcon_04').
    oxic_flux_variables:
        The two oxic remineralization pathway variables summed
        together for the flux denominator (default carrem_01,
        carrem_02 -- MiOM/MaOM, see romscope.io.remineralization for
        the same pair used elsewhere).
    include_annual:
        If True, also compute an 'Annual' entry as the unweighted mean
        of the four seasonal fields (equivalent to a per-month average
        across the full year, since each season contributes an equal
        3 months) -- confirmed with Eugene as the intended annual
        aggregation, not a separate independent sum over all months.

    Returns
    -------
    SeasonalBurialFields with one 2D field per season (and 'Annual' if
    requested) for storage, flux, and their ratio (burial efficiency).
    Each seasonal field is normalised to a PER-MONTH average: summed
    over all (year, included-month) timesteps, divided by
    (len(years) * 3) -- matching the original script's
    ``seq / len(yrange) / 3``.
    """
    storage_sum = {season: None for season in SEASON_ORDER}
    flux_sum = {season: None for season in SEASON_ORDER}

    for year in years:
        his_path = path_template_his.format(year=year)
        avg_path = path_template_avg.format(year=year)

        with Dataset(his_path, "r") as nc_his, Dataset(avg_path, "r") as nc_avg:
            if storage_sum[SEASON_ORDER[0]] is None:
                shape = np.asarray(nc_his.variables["h"]).shape
                for season in SEASON_ORDER:
                    storage_sum[season] = np.zeros(shape)
                    flux_sum[season] = np.zeros(shape)

            n_time = len(nc_his.variables["ocean_time"])
            for i in range(n_time):
                month = roms_time_to_datetime(nc_his.variables["ocean_time"][i]).month
                season = next(s for s, months in SEASON_MONTHS.items() if month in months)

                storage_step = np.nansum(nc_his.variables[storage_variable][i], axis=0)
                var_a, var_b = oxic_flux_variables
                flux_step = np.nansum(
                    nc_his.variables[var_a][i] + nc_his.variables[var_b][i], axis=0
                )

                storage_sum[season] += storage_step
                flux_sum[season] += flux_step

    storage, flux, burial_efficiency = {}, {}, {}
    for season in SEASON_ORDER:
        storage[season] = storage_sum[season] / len(years) / MONTHS_PER_SEASON
        flux[season] = flux_sum[season] / len(years) / MONTHS_PER_SEASON
        burial_efficiency[season] = storage[season] / flux[season]

    if include_annual:
        storage["Annual"] = np.mean([storage[s] for s in SEASON_ORDER], axis=0)
        flux["Annual"] = np.mean([flux[s] for s in SEASON_ORDER], axis=0)
        burial_efficiency["Annual"] = storage["Annual"] / flux["Annual"]

    return SeasonalBurialFields(storage=storage, flux=flux, burial_efficiency=burial_efficiency)
