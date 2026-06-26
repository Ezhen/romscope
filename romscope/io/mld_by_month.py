"""
Mixed layer depth (MLD) by month: CMEMS satellite-derived product vs
ROMS (with and without wave forcing).

Refactored from `Stratificationby_by_month.py`. Two confirmed bugs
fixed (see romscope.core.thermocline docstring): the wave run's
density gradient now uses the wave run's own profile consistently
(not mixed with the no-wave run), and the thermocline fallback
estimate is now actually used when the primary detection fails.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from romscope.core.thermocline import detect_thermocline_index
from romscope.core.types import GridData

# The months actually used in the source script (0-indexed: Jan=0),
# confirmed by Eugene as the intended quarterly selection: February,
# May, August, November.
DEFAULT_MONTH_INDICES = (1, 4, 7, 10)
DEFAULT_MONTH_NAMES = ("February", "May", "August", "November")


def load_grid(history_file: str | Path) -> GridData:
    with Dataset(history_file, "r") as nc:
        lon = np.asarray(nc.variables["lon_rho"][:])
        lat = np.asarray(nc.variables["lat_rho"][:])
        mask = np.asarray(nc.variables["mask_rho"][:])
    return GridData(lon=lon, lat=lat, mask=mask)


def load_cmems_mld(cmems_file: str | Path, month_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load CMEMS mixed layer depth (mlotst) for one month index.

    Returns
    -------
    (lon2d, lat2d, mld) -- all 2D, meshed.
    """
    with Dataset(cmems_file, "r") as nc:
        lon1d = np.asarray(nc.variables["longitude"][:])
        lat1d = np.asarray(nc.variables["latitude"][:])
        mld = np.asarray(nc.variables["mlotst"][month_index])
    lon2d, lat2d = np.meshgrid(lon1d, lat1d)
    return lon2d, lat2d, mld


def compute_roms_mld(
    nowav_file: str | Path,
    wav_file: str | Path,
    month_index: int,
    *,
    density_variable: str = "rho",
    shallow_only: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ROMS-derived MLD (no-wave and wave runs) for one month
    index, at every water grid cell.

    Parameters
    ----------
    nowav_file, wav_file:
        ROMS AVG NetCDFs (no-wave and wave-forced runs respectively)
        with monthly ``rho`` (or equivalent density variable), ``h``,
        ``Cs_r``, ``Cs_w``, ``mask_rho``.
    month_index:
        Index into the time dimension (0-indexed, e.g. 1 for
        February if the file has 12 monthly entries Jan-Dec).
    density_variable:
        Density variable name (default 'rho').
    shallow_only:
        Passed through to ``detect_thermocline_index`` -- default
        True matches the only variant the original script actually
        calls.

    Returns
    -------
    (mld_nowav, mld_wav) -- 2D MLD fields (metres), NaN over land.
    """
    with Dataset(nowav_file, "r") as nc_nowav, Dataset(wav_file, "r") as nc_wav:
        mask = np.asarray(nc_nowav.variables["mask_rho"][:])
        h = np.asarray(nc_nowav.variables["h"][:])
        cs_r = np.asarray(nc_nowav.variables["Cs_r"][:])
        cs_w = np.asarray(nc_nowav.variables["Cs_w"][:])

        temp_nowav = np.asarray(nc_nowav.variables[density_variable][month_index])
        temp_wav = np.asarray(nc_wav.variables[density_variable][month_index])

    h_r = h[np.newaxis, :, :] * cs_r[:, np.newaxis, np.newaxis] * -1.0
    h_w = h[np.newaxis, :, :] * cs_w[:, np.newaxis, np.newaxis] * -1.0
    d_h = h_r[1:] - h_r[:-1]

    d_rho_nowav = temp_nowav[1:] - temp_nowav[:-1]
    # FIXED: the original used temp_nowav[0:-1] here (mixing the two
    # runs); this uses temp_wav consistently, per Eugene's sign-off.
    d_rho_wav = temp_wav[1:] - temp_wav[:-1]

    grad_dens_nowav = np.abs(d_rho_nowav / d_h)
    grad_dens_wav = np.abs(d_rho_wav / d_h)

    ny, nx = mask.shape
    mld_nowav = np.zeros((ny, nx))
    mld_wav = np.zeros((ny, nx))

    for i in range(ny):
        for j in range(nx):
            if mask[i, j] == 1:
                t_nowav = detect_thermocline_index(
                    grad_dens_nowav[:, i, j], h_w[:, i, j], shallow_only=shallow_only,
                )
                mld_nowav[i, j] = h_w[t_nowav, i, j]

                t_wav = detect_thermocline_index(
                    grad_dens_wav[:, i, j], h_w[:, i, j], shallow_only=shallow_only,
                )
                mld_wav[i, j] = h_w[t_wav, i, j]

    mld_nowav = np.where(mask == 0, np.nan, mld_nowav)
    mld_wav = np.where(mask == 0, np.nan, mld_wav)

    return mld_nowav, mld_wav
