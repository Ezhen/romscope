"""
ROMS-native NetCDF readers.

Conventions assumed: lon_rho/lat_rho/mask_rho/h grid variables, and
sediment tracer variables named like `mudfrac_<NN>` (bed-fraction
tracers, dimensions [time, bed_layer, eta_rho, xi_rho]).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from romscope.core.types import GridData, FieldData

DEPTH_FLOOR_M = -200  # see romscope.plot.grid_extent for the rationale


def load_grid(grid_file: str | Path) -> GridData:
    """Load lon/lat/mask from a ROMS grid/history NetCDF file."""
    with Dataset(grid_file, "r") as nc:
        lon = np.asarray(nc.variables["lon_rho"][:])
        lat = np.asarray(nc.variables["lat_rho"][:])
        mask = np.asarray(nc.variables["mask_rho"][:]) if "mask_rho" in nc.variables else None
    return GridData(lon=lon, lat=lat, mask=mask)


def load_bathymetry(grid_file: str | Path) -> FieldData:
    """Load bathymetry ('h', positive-down in ROMS) as a FieldData in
    metres, negative below sea level, land masked NaN, floored at
    DEPTH_FLOOR_M (matches romscope.plot.grid_extent's behaviour).
    """
    with Dataset(grid_file, "r") as nc:
        mask = np.asarray(nc.variables["mask_rho"][:])
        depth_m = -1.0 * np.asarray(nc.variables["h"][:])

    depth_m = np.where(depth_m < DEPTH_FLOOR_M, DEPTH_FLOOR_M, depth_m)
    depth_m = np.where(mask == 0, np.nan, depth_m)
    return FieldData(values=depth_m, name="bathymetry", units="m")


def load_mud_fraction(
    history_file: str | Path,
    *,
    n_mud_classes: int = 2,
    time_index: int = -1,
    bed_layer_index: int = 0,
    variable: str = "mudfrac_01",
) -> FieldData:
    """Load total mud fraction (%) from a ROMS sediment bed history file.

    Parameters
    ----------
    history_file:
        ROMS history/restart NetCDF containing the mud bed-fraction
        tracer (default variable name 'mudfrac_01').
    n_mud_classes:
        Number of bed sediment classes sharing identical properties
        that together constitute "mud" in this sediment configuration.
        The stored variable holds the fraction for *one* such class;
        the total mud fraction is `variable * n_mud_classes`. This is
        a property of how the sediment module was configured at
        coupling time (see CE2COAST_BGC sediment setup), not a tunable
        plotting parameter -- default of 2 matches Eugene's setup
        (two identical mud classes, used to match internal tracer
        counting). Pass a different value only if you know the actual
        sediment class configuration differs.
    time_index, bed_layer_index:
        Index into the time and bed-layer dimensions of the variable
        (shape is typically [time, bed_layer, eta_rho, xi_rho]).
    variable:
        Name of the mud bed-fraction NetCDF variable.

    Returns
    -------
    FieldData with values as a percentage (0-100), land/invalid left
    as whatever the source NetCDF provides (no masking applied here --
    apply a grid mask separately if needed).
    """
    with Dataset(history_file, "r") as nc:
        frac = np.asarray(nc.variables[variable][time_index, bed_layer_index])

    mud_pct = frac * n_mud_classes * 100.0
    return FieldData(values=mud_pct, name="mud_fraction", units="%")
