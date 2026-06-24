"""
Loaders for tidal current speed from two data sources:
- TPXO (pre-computed current amplitude already extracted onto the grid)
- ROMS (harmonic decomposition of simulated surface u/v velocity)

Refactored from `Tidal_currents.py`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from romscope.core.tidal_decomposition import (
    TidalCurrentField,
    check_record_length,
    decompose_grid_tidal_currents,
)
from romscope.core.time_coords import cf_time_to_datetimes
from romscope.core.types import GridData


def load_grid(grid_or_history_file: str | Path) -> GridData:
    """Load lon/lat/mask from a ROMS grid or history NetCDF file."""
    with Dataset(grid_or_history_file, "r") as nc:
        lon = np.asarray(nc.variables["lon_rho"][:])
        lat = np.asarray(nc.variables["lat_rho"][:])
        mask = np.asarray(nc.variables["mask_rho"][:]) if "mask_rho" in nc.variables else None
    return GridData(lon=lon, lat=lat, mask=mask)


def load_tpxo_current_speed(
    tides_file: str | Path,
    *,
    m2_index: int = 0,
    s2_index: int = 1,
    speed_variable: str = "tide_Cmax",
) -> TidalCurrentField:
    """Load pre-computed M2/S2 maximum current speed from a reference
    tide file (e.g. TPXO already extracted onto the model grid).

    Parameters
    ----------
    tides_file:
        NetCDF with ``tide_Cmax`` (or equivalent), dimensioned
        [constituent, eta_rho, xi_rho].
    m2_index, s2_index:
        Constituent-dimension indices. Default 0, 1 matches the
        original script's ``tcax[0]``/``tcax[1]``.
    speed_variable:
        Variable name for the current speed/magnitude field. Unlike
        the SSH tides loader, this is already a speed (not separate
        u/v amplitudes needing combination) -- the original script
        reads it directly with no further computation.

    Returns
    -------
    TidalCurrentField. Note the original script loads s2 into a
    variable but the actual plotted quantity is M2 only
    (`a2 = m2#+s2` -- the S2 addition is commented out) -- s2_speed
    is still returned here since it's available with no extra cost,
    but only m2_speed was ever plotted in the source script.
    """
    with Dataset(tides_file, "r") as nc:
        speed = np.asarray(nc.variables[speed_variable][:])
        m2_speed = speed[m2_index]
        s2_speed = speed[s2_index] if speed.shape[0] > s2_index else None

    return TidalCurrentField(m2_speed=m2_speed, s2_speed=s2_speed)


def load_roms_uv_and_decompose(
    history_file: str | Path,
    *,
    time_stride: int = 5,
    time_variable: str = "ocean_time",
    u_variable: str = "u_eastward",
    v_variable: str = "v_northward",
    hours_per_native_step: float = 1.0,
    compute_s2: bool = False,
    decompose_fn=None,
    lookup_mode: str = "index",
    checkpoint_path: str | Path | None = None,
    checkpoint_every: int = 500,
    progress_every: int = 100,
    skip_record_length_check: bool = False,
) -> TidalCurrentField:
    """Load surface eastward/northward velocity from a ROMS history
    file and run harmonic decomposition at every water cell to
    extract M2 (and optionally S2) current speed.

    Parameters
    ----------
    history_file:
        ROMS history NetCDF with ``u_eastward``, ``v_northward`` (4D:
        [time, s_rho, eta_rho, xi_rho] -- only the surface layer,
        index -1, is used, matching the original script), and
        ``mask_rho``.
    time_stride:
        Use every Nth timestep (default 5, matching the original
        script's ``[::5]`` subsampling -- per Eugene, the source data
        is hourly and this was subsampled down from that after
        initially running at full resolution).
    hours_per_native_step:
        The file's native (pre-subsampling) timestep size in hours,
        used together with ``time_stride`` for the record-length
        sanity check -- the EFFECTIVE step after subsampling is
        ``hours_per_native_step * time_stride``.
    compute_s2:
        If True, also compute S2 current speed (default False,
        matching the original script, which left this commented out).
    decompose_fn, lookup_mode, checkpoint_path, checkpoint_every,
    progress_every, skip_record_length_check:
        As in ``romscope.core.tidal_decomposition.decompose_grid_tidal_currents``
        / ``check_record_length``.

    Returns
    -------
    TidalCurrentField.
    """
    with Dataset(history_file, "r") as nc:
        mask = np.asarray(nc.variables["mask_rho"][:])
        time_units = nc.variables[time_variable].units
        time_values = np.asarray(nc.variables[time_variable][::time_stride])
        times = cf_time_to_datetimes(time_values, time_units)

        if not skip_record_length_check:
            effective_hours_per_step = hours_per_native_step * time_stride
            check_record_length(len(times), effective_hours_per_step)

        u_surface = np.asarray(nc.variables[u_variable][::time_stride, -1])
        v_surface = np.asarray(nc.variables[v_variable][::time_stride, -1])

    return decompose_grid_tidal_currents(
        u_surface, v_surface, times, mask,
        decompose_fn=decompose_fn, lookup_mode=lookup_mode, compute_s2=compute_s2,
        checkpoint_path=checkpoint_path, checkpoint_every=checkpoint_every,
        progress_every=progress_every,
    )
