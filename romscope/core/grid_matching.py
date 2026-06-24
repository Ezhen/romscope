"""Nearest-valid-grid-cell lookup for station-based extraction/validation.

This generalizes a pattern used across several romscope scripts: given
a list of named station lon/lat points and a model grid with a land
mask, find the nearest *water* grid cell to each station (not just the
nearest cell outright, since the nearest cell by raw distance can be
land if the station sits close to the coastline).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from romscope.core.types import GridData


@dataclass
class StationGridMatch:
    """Result of matching named stations to their nearest water grid cell."""

    names: list[str]
    eta_index: np.ndarray  # int, grid row index (first NetCDF spatial dim)
    xi_index: np.ndarray  # int, grid column index (second NetCDF spatial dim)
    matched_lon: np.ndarray  # lon of the matched grid cell (not the station's own lon)
    matched_lat: np.ndarray
    distance_deg: np.ndarray  # straight lon/lat distance from station to matched cell


def find_nearest_water_cells(
    station_lon: np.ndarray,
    station_lat: np.ndarray,
    grid: GridData,
    station_names: list[str] | None = None,
) -> StationGridMatch:
    """For each station, find the nearest grid cell that is NOT land.

    Replaces the original per-station, per-iteration KDTree rebuild
    (`Remineralization_at_stations.py`'s while-loop that zeroed out
    matched land points and re-queried) with a single KDTree built
    once over only the water cells -- equivalent end result (nearest
    water cell to each station), but O(1) tree builds instead of one
    rebuild per loop iteration, and with no reliance on which corner
    of the grid happens to be land for the loop to do real work.

    Parameters
    ----------
    station_lon, station_lat:
        Station coordinates to match.
    grid:
        Must have `grid.mask` set (1=water, 0=land).
    station_names:
        Optional names for the stations, carried through to the result.

    Returns
    -------
    StationGridMatch with one entry per input station.
    """
    if grid.mask is None:
        raise ValueError(
            "grid.mask is None -- find_nearest_water_cells needs a land "
            "mask to exclude land cells from the search."
        )

    water = grid.mask != 0
    water_eta, water_xi = np.where(water)
    water_lon = grid.lon[water_eta, water_xi]
    water_lat = grid.lat[water_eta, water_xi]

    tree = cKDTree(np.column_stack([water_lon, water_lat]))
    query_points = np.column_stack([np.asarray(station_lon), np.asarray(station_lat)])
    distances, water_point_idx = tree.query(query_points)

    eta_index = water_eta[water_point_idx]
    xi_index = water_xi[water_point_idx]

    n = len(station_lon)
    names = station_names if station_names is not None else [f"station_{i}" for i in range(n)]

    return StationGridMatch(
        names=list(names),
        eta_index=eta_index,
        xi_index=xi_index,
        matched_lon=grid.lon[eta_index, xi_index],
        matched_lat=grid.lat[eta_index, xi_index],
        distance_deg=distances,
    )
