"""Generic station-list loading, independent of any model's NetCDF
conventions -- stations are just named points, so this has no place in
the ROMS-specific io layer.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from romscope.core.types import StationSet

# Accepted names for the optional grouping column, checked in this
# order. 'group' is the canonical name; 'country' is accepted too since
# some existing CSVs (e.g. coastal_stations_north_sea.csv) were written
# with a country column before 'group' became the convention.
_GROUP_COLUMN_ALIASES = ("group", "country")


def load_stations(stations_csv: str | Path) -> StationSet:
    """Load a station list from CSV with columns name, lon, lat, and
    an optional grouping column (accepted as either 'group' or
    'country')."""
    df = pd.read_csv(stations_csv, comment="#")

    group_col = next((c for c in _GROUP_COLUMN_ALIASES if c in df.columns), None)
    group = df[group_col].tolist() if group_col is not None else None

    return StationSet(
        names=df["name"].tolist(),
        lon=df["lon"].to_numpy(dtype=float),
        lat=df["lat"].to_numpy(dtype=float),
        group=group,
    )
