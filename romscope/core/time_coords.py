"""
CF-convention time coordinate parsing.

Reads a NetCDF time variable's ``units`` attribute (e.g. "seconds
since 1993-01-01 00:00:00") dynamically, rather than relying on a
hardcoded origin -- different ROMS runs in this script family use
different origins (1858-11-17, 1993-01-01, 1981-01-01 have all
appeared across different scripts), and satellite products are
re-released yearly on CMEMS with their own time coordinate, so always
reading from the file's own metadata is the only robust approach.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta

import numpy as np

_CF_UNITS_PATTERN = re.compile(
    r"(seconds|minutes|hours|days)\s+since\s+(\d{4}-\d{2}-\d{2})[T\s]?(\d{2}:\d{2}:\d{2})?"
)
_SECONDS_PER_UNIT = {"seconds": 1, "minutes": 60, "hours": 3600, "days": 86400}


def parse_cf_time_units(units: str) -> tuple[datetime, int]:
    """Parse a CF-style time units string.

    Parameters
    ----------
    units:
        e.g. "seconds since 1993-01-01 00:00:00" or "days since
        1981-01-01T00:00:00".

    Returns
    -------
    (origin, seconds_per_unit)
    """
    match = _CF_UNITS_PATTERN.match(units.strip())
    if not match:
        raise ValueError(f"Cannot parse CF time units string: {units!r}")
    unit, date_str, time_str = match.groups()
    time_str = time_str or "00:00:00"
    origin = datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H:%M:%S")
    return origin, _SECONDS_PER_UNIT[unit]


def cf_time_to_datetimes(time_values: np.ndarray, units: str) -> list[datetime]:
    """Convert an array of CF time-coordinate values to datetimes,
    using the units string's own origin and unit (not a hardcoded
    constant from elsewhere)."""
    origin, seconds_per_unit = parse_cf_time_units(units)
    return [origin + timedelta(seconds=float(v) * seconds_per_unit) for v in np.asarray(time_values)]
