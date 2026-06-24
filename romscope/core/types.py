"""
Shared internal data representation for romscope.

Every io adapter (native ROMS, or future COHERENS/NEMO adapters) must
produce these types; every plot module consumes only these types and
never touches a NetCDF handle directly. This is what keeps plot code
model-agnostic even though the io layer is currently ROMS-specific.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GridData:
    """2D curvilinear grid geometry, shared by all field/bathymetry plots."""

    lon: np.ndarray  # 2D, deg E
    lat: np.ndarray  # 2D, deg N
    mask: np.ndarray | None = None  # 2D, 1=water/0=land, if available


@dataclass
class FieldData:
    """A single 2D scalar field on a GridData, e.g. bathymetry, mud
    fraction, sediment bed type. Land should already be masked as NaN
    by the loader, consistent with `grid.mask`.
    """

    values: np.ndarray  # 2D, same shape as the associated GridData
    name: str
    units: str | None = None


@dataclass
class StationSet:
    """Named point locations to overlay on a map (monitoring stations,
    sampling sites, river mouths, etc). Generic across plot types.
    """

    names: list[str]
    lon: np.ndarray
    lat: np.ndarray
    group: list[str] | None = None  # optional grouping, e.g. country/region
