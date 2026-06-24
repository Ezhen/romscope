"""
Loaders for tidal amplitude/phase from two data sources:
- TPXO (or any pre-computed reference tide model already extracted
  onto the model grid, e.g. 'Tides_GRANDPARENT.nc')
- ROMS (harmonic decomposition of simulated sea surface height)

Refactored from `Tides_Amp_TPXO.py` and `Tides_Amp_ROMS.py`.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from romscope.core.tidal_decomposition import TidalConstituentField, check_record_length, decompose_grid_tides
from romscope.core.time_coords import cf_time_to_datetimes
from romscope.core.types import GridData


def load_grid(grid_file: str | Path) -> GridData:
    """Load lon/lat/mask from a ROMS grid NetCDF file."""
    with Dataset(grid_file, "r") as nc:
        lon = np.asarray(nc.variables["lon_rho"][:])
        lat = np.asarray(nc.variables["lat_rho"][:])
        mask = np.asarray(nc.variables["mask_rho"][:])
    return GridData(lon=lon, lat=lat, mask=mask)


def load_tpxo_constituents(
    tides_file: str | Path,
    *,
    m2_index: int = 0,
    s2_index: int = 1,
    amplitude_variable: str = "tide_Eamp",
    phase_variable: str = "tide_Ephase",
) -> TidalConstituentField:
    """Load pre-computed M2/S2 amplitude/phase from a reference tide
    file (e.g. TPXO already extracted onto the model grid).

    Parameters
    ----------
    tides_file:
        NetCDF with ``tide_Eamp``/``tide_Ephase`` (or equivalent),
        dimensioned [constituent, eta_rho, xi_rho].
    m2_index, s2_index:
        Constituent-dimension indices for M2 and S2. Default 0, 1
        matches the original script's ``tide_Eamp[0]``/``[1]`` --
        this file's own constituent ordering is a property of however
        it was generated/extracted (e.g. by a TPXO extraction tool),
        not something romscope can verify; confirm against that
        tool's documentation if unsure.
    amplitude_variable, phase_variable:
        Variable names. Note phase is only loaded for M2 in the
        original script (S2 phase, index 1 of tide_Ephase, was never
        read) -- only M2 phase is loaded here too, for parity.

    Returns
    -------
    TidalConstituentField (s2_phase will be NaN-filled, matching the
    original script's behaviour of never reading/plotting it).
    """
    with Dataset(tides_file, "r") as nc:
        m2_amp = np.asarray(nc.variables[amplitude_variable][m2_index])
        s2_amp = np.asarray(nc.variables[amplitude_variable][s2_index])
        m2_phase = np.asarray(nc.variables[phase_variable][m2_index])

    return TidalConstituentField(
        m2_amplitude=m2_amp,
        m2_phase=m2_phase,
        s2_amplitude=s2_amp,
        s2_phase=np.full_like(s2_amp, np.nan),
    )


def load_roms_zeta_and_decompose(
    history_file: str | Path,
    *,
    n_timesteps: int | None = None,
    time_variable: str = "ocean_time",
    hours_per_step: float = 1.0,
    decompose_fn=None,
    lookup_mode: str = "index",
    checkpoint_path: str | Path | None = None,
    checkpoint_every: int = 500,
    progress_every: int = 100,
    skip_record_length_check: bool = False,
) -> TidalConstituentField:
    """Load sea surface height (zeta) from a ROMS history file and run
    harmonic decomposition at every water cell to extract M2/S2.

    Parameters
    ----------
    history_file:
        ROMS history NetCDF with ``zeta``, ``mask_rho``, and a
        CF-compliant time units attribute on ``time_variable``.
    n_timesteps:
        Number of timesteps to use (from the start of the file). If
        None, uses the full time axis. The original script hardcoded
        74 -- almost certainly a quick-test slice; pass this
        explicitly rather than relying on a romscope default, and see
        the record-length warning this triggers if too short.
    hours_per_step:
        Time step size in hours, used only for the record-length
        sanity check (not for decomposition itself, which uses the
        actual parsed datetimes).
    decompose_fn, lookup_mode, checkpoint_path, checkpoint_every,
    progress_every:
        Passed through to ``decompose_grid_tides``.
    skip_record_length_check:
        If True, suppress the M2/S2 separation warning.

    Returns
    -------
    TidalConstituentField with M2/S2 amplitude/phase, NaN over land.
    """
    with Dataset(history_file, "r") as nc:
        mask = np.asarray(nc.variables["mask_rho"][:])
        time_units = nc.variables[time_variable].units
        time_values = nc.variables[time_variable][:]
        if n_timesteps is not None:
            time_values = time_values[:n_timesteps]
        times = cf_time_to_datetimes(time_values, time_units)

        if not skip_record_length_check:
            check_record_length(len(times), hours_per_step)

        zeta = np.asarray(nc.variables["zeta"][: len(times)])

    return decompose_grid_tides(
        zeta, times, mask,
        decompose_fn=decompose_fn, lookup_mode=lookup_mode,
        checkpoint_path=checkpoint_path, checkpoint_every=checkpoint_every,
        progress_every=progress_every,
    )
