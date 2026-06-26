"""
io loader for the months-of-stratification climatology.

Refactored from `Stratification_numlber_of_months.py`, with the
quarterly-month fix applied (see
romscope.core.stratification_climatology module docstring).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from romscope.core.stratification_climatology import (
    MONTH_INDICES,
    is_mixed,
    months_of_stratification,
    salinity_stratification_boundary,
)
from romscope.core.types import GridData


def load_grid_with_depth(grid_file: str | Path) -> tuple[GridData, np.ndarray]:
    with Dataset(grid_file, "r") as nc:
        lon = np.asarray(nc.variables["lon_rho"][:])
        lat = np.asarray(nc.variables["lat_rho"][:])
        mask = np.asarray(nc.variables["mask_rho"][:])
        h = np.asarray(nc.variables["h"][:])
    return GridData(lon=lon, lat=lat, mask=mask), h


def compute_stratification_climatology(
    years: list[int],
    mld_path_template: str,
    surface_bottom_salt_path_template: str,
    h: np.ndarray,
    mask: np.ndarray,
    *,
    mld_variable: str = "MLD",
    surface_salt_variable: str = "surf_salt",
    bottom_salt_variable: str = "bott_salt",
    month_indices: tuple[int, ...] = MONTH_INDICES,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute months-of-stratification count and the salinity
    stratification boundary, across years, using the fixed quarterly
    month selection (Feb/May/Aug/Nov).

    Parameters
    ----------
    years:
        Years to include.
    mld_path_template:
        Format string with a ``{year}`` placeholder for the MLD
        NetCDF path.
    surface_bottom_salt_path_template:
        Format string with a ``{year}`` placeholder for the
        surface/bottom salinity NetCDF path.
    h, mask:
        Bathymetry and land mask (assumed constant across years).
    mld_variable, surface_salt_variable, bottom_salt_variable:
        Variable names.
    month_indices:
        Which month indices to sample (default: the confirmed
        quarterly Feb/May/Aug/Nov selection).

    Returns
    -------
    (months_count, salinity_boundary) -- both 2D fields.
    """
    all_mixed_flags = []
    all_salt_diff = []
    all_surface_salt = []

    for year in years:
        mld_path = mld_path_template.format(year=year)
        salt_path = surface_bottom_salt_path_template.format(year=year)

        with Dataset(mld_path, "r") as nc_mld, Dataset(salt_path, "r") as nc_salt:
            for month_idx in month_indices:
                mld = np.asarray(nc_mld.variables[mld_variable][month_idx])
                surf_salt = np.asarray(nc_salt.variables[surface_salt_variable][month_idx])
                bott_salt = np.asarray(nc_salt.variables[bottom_salt_variable][month_idx])

                all_mixed_flags.append(is_mixed(mld, h))
                all_salt_diff.append(bott_salt - surf_salt)
                all_surface_salt.append(surf_salt)

    mixed_flags = np.array(all_mixed_flags)
    salt_diff = np.array(all_salt_diff)
    surface_salt = np.array(all_surface_salt)

    months_count = months_of_stratification(mixed_flags, mask, h)
    salinity_boundary = salinity_stratification_boundary(salt_diff, surface_salt, mask)

    return months_count, salinity_boundary
