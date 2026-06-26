"""
Multi-year, multi-season transport transect time series.

Loads monthly ubar/vbar for each year, computes seasonal means,
rotates to true east/north, and runs all 8 (+3 Trench candidate)
transects -- the outer loop structure of `Transport_transections.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from romscope.core.transects import (
    SEASON_ORDER,
    TransectTransports,
    compute_transect_transports,
    seasonal_mean_uv,
)
from romscope.core.types import GridData

DEFAULT_U_VARIABLE_CANDIDATES = ("ubar_east", "ubar_eastward")
DEFAULT_V_VARIABLE_CANDIDATES = ("vbar_north", "vbar_northward")


def _first_present_variable(nc, candidates: tuple[str, ...]) -> str:
    for name in candidates:
        if name in nc.variables:
            return name
    raise KeyError(
        f"None of the candidate variable names {candidates} were found "
        f"in this file. Available variables: {list(nc.variables.keys())}"
    )


@dataclass
class TransectTransportTimeSeries:
    """Transport time series across years and seasons.

    ``by_year_season[year][season]`` -> TransectTransports.
    """

    years: list[int]
    by_year_season: dict[int, dict[str, TransectTransports]] = field(default_factory=dict)

    def mean_and_std(self, transect: str, season: str) -> tuple[float, float]:
        """Mean and std (across years) of one transect's transport for
        one season. ``transect`` is an attribute name on
        TransectTransports (e.g. 'dover', 'ns_north_outflow') -- does
        not apply to 'trench' (use trench_mean_and_std instead, since
        it has 3 candidate sub-values).
        """
        values = [getattr(self.by_year_season[y][season], transect) for y in self.years]
        return float(np.nanmean(values)), float(np.nanstd(values))

    def trench_mean_and_std(self, season: str, candidate: str) -> tuple[float, float]:
        values = [self.by_year_season[y][season].trench[candidate] for y in self.years]
        return float(np.nanmean(values)), float(np.nanstd(values))


def load_grid_with_bathymetry_and_angle(grid_file: str | Path) -> tuple[GridData, np.ndarray, np.ndarray]:
    with Dataset(grid_file, "r") as nc:
        lon = np.asarray(nc.variables["lon_rho"][:])
        lat = np.asarray(nc.variables["lat_rho"][:])
        mask = np.asarray(nc.variables["mask_rho"][:])
        h = np.asarray(nc.variables["h"][:])
        angle = np.asarray(nc.variables["angle"][:])
    return GridData(lon=lon, lat=lat, mask=mask), h, angle


def compute_transect_transport_time_series(
    years: list[int],
    path_template: str,
    h: np.ndarray,
    angle: np.ndarray,
    *,
    u_variable_candidates: tuple[str, ...] = DEFAULT_U_VARIABLE_CANDIDATES,
    v_variable_candidates: tuple[str, ...] = DEFAULT_V_VARIABLE_CANDIDATES,
    seasons: tuple[str, ...] = SEASON_ORDER,
    rotate: bool = True,
) -> TransectTransportTimeSeries:
    """Run the full transect transport calculation across years and
    seasons.

    Parameters
    ----------
    years:
        Years to process.
    path_template:
        Format string with a ``{year}`` placeholder for the monthly
        ubar/vbar NetCDF path.
    h, angle:
        Bathymetry and grid angle (assumed constant across years --
        loaded once via ``load_grid_with_bathymetry_and_angle`` from
        any one representative file, matching the original script's
        approach of loading these from a single fixed reference file
        rather than per-year).
    u_variable_candidates, v_variable_candidates:
        Variable name fallbacks, tried in order.
    seasons:
        Which seasons to compute (default: all 5, including 'year').
    rotate:
        Apply the grid-angle rotation (default True, matching the
        original's always-on ``angle_turn=True``).

    Returns
    -------
    TransectTransportTimeSeries.
    """
    by_year_season: dict[int, dict[str, TransectTransports]] = {}

    for year in years:
        path = path_template.format(year=year)
        with Dataset(path, "r") as nc:
            u_var = _first_present_variable(nc, u_variable_candidates)
            v_var = _first_present_variable(nc, v_variable_candidates)
            u_monthly = np.asarray(nc.variables[u_var][:])
            v_monthly = np.asarray(nc.variables[v_var][:])

        by_year_season[year] = {}
        for season in seasons:
            u, v = seasonal_mean_uv(u_monthly, v_monthly, season, angle=angle, rotate=rotate)
            by_year_season[year][season] = compute_transect_transports(u, v, h)

    return TransectTransportTimeSeries(years=list(years), by_year_season=by_year_season)
