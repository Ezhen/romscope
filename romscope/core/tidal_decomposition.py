"""
Tidal harmonic decomposition over a model grid, via pytides.

Wraps `pytides.tide.Tide.decompose`, called once per water grid cell
on a ROMS sea-surface-height (zeta) time series, extracting M2 and S2
amplitude/phase. This is inherently a per-cell loop (pytides has no
vectorised multi-series API), so this module adds progress reporting
and checkpointing rather than true vectorisation.

Refactored from `Tides_Amp_ROMS.py`.

IMPORTANT -- environment note: pytides (sam-cox/pytides) is a Python
2-only package and does not install cleanly under Python 3.12 in a
standard pip environment (tested during development of this module;
several common forks -- pytides2, pytidespy3 -- also failed to
install here). This module's pytides-calling code could therefore
only be written against the documented API and verified with a mock
decomposition function matching that API's shape -- NOT run against
the real library. Confirm this actually runs correctly against your
real pytides installation on NIC5 (where the original script
presumably already runs) before trusting it for a publication figure.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

# Fixed constituent indices, as in the original script's
# az1_u[1]/az1_u[2] -- trusted per Eugene's explicit instruction
# (treating pytides as an external library whose constituent order is
# stable). NOTE: pytides' own documentation and usage examples
# consistently extract constituents BY NAME
# (`tide.model['constituent']` holds named objects with a `.name`
# attribute), not by fixed position, and the project describes itself
# as not fully documented/stable -- if this default ever produces a
# result inconsistent with name-based lookup, that's the first thing
# to check. Set CONSTITUENT_LOOKUP_MODE='name' to use the safer
# (slightly slower) name-based path instead.
M2_FIXED_INDEX = 1
S2_FIXED_INDEX = 2
CONSTITUENT_LOOKUP_MODE = "index"  # 'index' or 'name'

# Minimum record length to resolve M2 (12.4206 h) from S2 (12.0000 h)
# without significant aliasing: roughly one full beat period between
# the two frequencies. This is a commonly cited rule of thumb for
# tidal harmonic analysis, not a hard guarantee -- treat it as a
# sanity check, not a certified sufficient condition.
M2_S2_BEAT_PERIOD_HOURS = 354.4  # ~14.77 days
MINIMUM_RECOMMENDED_RECORD_HOURS = M2_S2_BEAT_PERIOD_HOURS * 2  # ~30 days, a safer margin


@dataclass
class TidalConstituentField:
    """M2 and S2 amplitude/phase, domain-mapped."""

    m2_amplitude: np.ndarray
    m2_phase: np.ndarray
    s2_amplitude: np.ndarray
    s2_phase: np.ndarray


def check_record_length(n_timesteps: int, hours_per_step: float) -> None:
    """Warn (but don't raise) if the time series is likely too short
    to cleanly separate M2 and S2.
    """
    record_hours = n_timesteps * hours_per_step
    if record_hours < MINIMUM_RECOMMENDED_RECORD_HOURS:
        import warnings
        warnings.warn(
            f"Record length is {record_hours:.1f} hours ({n_timesteps} steps x "
            f"{hours_per_step}h). M2 and S2 are close in frequency (periods "
            f"12.42h vs 12.00h) and need roughly {MINIMUM_RECOMMENDED_RECORD_HOURS:.0f}h "
            f"({MINIMUM_RECOMMENDED_RECORD_HOURS/24:.0f} days) of record to separate "
            f"cleanly without aliasing between them. Results from a shorter record "
            f"(the original script used only 74 hourly steps =~3 days) may not "
            f"reliably distinguish M2 from S2 -- treat with caution.",
            UserWarning,
            stacklevel=2,
        )


def _extract_m2_s2(decompose_result, *, lookup_mode: str = CONSTITUENT_LOOKUP_MODE) -> tuple[float, float, float, float]:
    """Extract (m2_amp, m2_phase, s2_amp, s2_phase) from a pytides
    Tide.decompose() result, by fixed index (default, per Eugene) or
    by constituent name (safer fallback -- see module docstring).
    """
    amplitude = decompose_result.model["amplitude"]
    phase = decompose_result.model["phase"]

    if lookup_mode == "index":
        return (
            float(amplitude[M2_FIXED_INDEX]), float(phase[M2_FIXED_INDEX]),
            float(amplitude[S2_FIXED_INDEX]), float(phase[S2_FIXED_INDEX]),
        )
    elif lookup_mode == "name":
        names = [c.name for c in decompose_result.model["constituent"]]
        m2_idx = names.index("M2")
        s2_idx = names.index("S2")
        return (
            float(amplitude[m2_idx]), float(phase[m2_idx]),
            float(amplitude[s2_idx]), float(phase[s2_idx]),
        )
    else:
        raise ValueError(f"lookup_mode must be 'index' or 'name', got {lookup_mode!r}")


def decompose_grid_tides(
    zeta: np.ndarray,
    times: list,
    mask: np.ndarray,
    *,
    decompose_fn=None,
    lookup_mode: str = CONSTITUENT_LOOKUP_MODE,
    checkpoint_path: str | Path | None = None,
    checkpoint_every: int = 500,
    progress_every: int = 100,
) -> TidalConstituentField:
    """Run harmonic decomposition at every water grid cell.

    Parameters
    ----------
    zeta:
        Sea surface height time series, shape (n_time, n_eta, n_xi).
    times:
        List of datetimes, length n_time, matching zeta's time axis.
    mask:
        2D water mask (1=water, 0=land), shape (n_eta, n_xi). Matches
        the original script's `mask_rho` convention.
    decompose_fn:
        The decomposition function to call as
        ``decompose_fn(series, times) -> result_with_model_dict``.
        Defaults to ``pytides.tide.Tide.decompose`` if not given (the
        import is deferred so this module can be imported without
        pytides installed, e.g. for testing the surrounding logic
        with a mock).
    lookup_mode:
        'index' (default, fixed [1]/[2] positions) or 'name'
        (constituent-name lookup) -- see module docstring.
    checkpoint_path:
        If given, periodically save progress to this path (as JSON)
        so a long-running decomposition can be resumed if interrupted.
        If the file already exists, resumes from it.
    checkpoint_every:
        Save a checkpoint after this many newly-processed cells.
    progress_every:
        Print a progress line every this many cells.

    Returns
    -------
    TidalConstituentField with M2/S2 amplitude/phase, NaN over land
    and any unprocessed cells.

    Notes
    -----
    This loops over every water cell individually -- pytides has no
    vectorised multi-series decomposition API, so true vectorisation
    isn't available without reimplementing the harmonic fit. What this
    function adds over the original script's bare loop is: a
    record-length sanity warning, resumable checkpointing, and
    progress reporting, so a long grid-wide run on a cluster doesn't
    silently restart from zero after an interruption.
    """
    if decompose_fn is None:
        from pytides.tide import Tide
        decompose_fn = Tide.decompose

    n_eta, n_xi = mask.shape
    m2_amp = np.full((n_eta, n_xi), np.nan)
    m2_phase = np.full((n_eta, n_xi), np.nan)
    s2_amp = np.full((n_eta, n_xi), np.nan)
    s2_phase = np.full((n_eta, n_xi), np.nan)

    done_cells = set()
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        with open(checkpoint_path) as f:
            checkpoint = json.load(f)
        for key, vals in checkpoint.items():
            i, j = map(int, key.split(","))
            m2_amp[i, j], m2_phase[i, j], s2_amp[i, j], s2_phase[i, j] = vals
            done_cells.add((i, j))
        print(f"Resumed from checkpoint: {len(done_cells)} cells already done.")

    water_cells = [(i, j) for i in range(n_eta) for j in range(n_xi) if mask[i, j] == 1]
    n_total = len(water_cells)
    n_processed_this_run = 0
    checkpoint_buffer = {}

    for n, (i, j) in enumerate(water_cells):
        if (i, j) in done_cells:
            continue

        result = decompose_fn(zeta[:, i, j], times)
        m2_a, m2_p, s2_a, s2_p = _extract_m2_s2(result, lookup_mode=lookup_mode)
        m2_amp[i, j], m2_phase[i, j] = m2_a, m2_p
        s2_amp[i, j], s2_phase[i, j] = s2_a, s2_p

        n_processed_this_run += 1
        if checkpoint_path is not None:
            checkpoint_buffer[f"{i},{j}"] = [m2_a, m2_p, s2_a, s2_p]

        if progress_every and n_processed_this_run % progress_every == 0:
            print(f"Decomposed {n+1}/{n_total} water cells "
                  f"({n_processed_this_run} this run)...")

        if checkpoint_path is not None and n_processed_this_run % checkpoint_every == 0:
            _save_checkpoint(checkpoint_path, checkpoint_buffer)

    if checkpoint_path is not None and checkpoint_buffer:
        _save_checkpoint(checkpoint_path, checkpoint_buffer)

    return TidalConstituentField(
        m2_amplitude=m2_amp, m2_phase=m2_phase,
        s2_amplitude=s2_amp, s2_phase=s2_phase,
    )


@dataclass
class TidalCurrentField:
    """M2 (and optionally S2) tidal current speed, domain-mapped.

    Current speed here is the magnitude of the constituent's velocity
    amplitude vector, combining the eastward and northward components:
    speed = sqrt(u_amplitude^2 + v_amplitude^2). This is a genuinely
    different derived quantity than the scalar sea-surface-height
    amplitude in TidalConstituentField -- don't conflate the two.
    """

    m2_speed: np.ndarray
    s2_speed: np.ndarray | None = None  # None if S2 wasn't computed


def current_speed_from_uv(u_amplitude: float, v_amplitude: float) -> float:
    """Combine eastward/northward constituent amplitude into a scalar
    current speed: sqrt(u^2 + v^2).

    This is the standard tidal-ellipse-free approximation used in the
    original script (`(az1_u[k]**2+az2_u[k]**2)**0.5`) -- it is NOT
    the same as the semi-major axis of the true tidal ellipse (which
    also depends on the phase difference between u and v and would
    need a proper ellipse decomposition, e.g. via the `ellipse` module
    imported but not actually used for this calculation in either
    Tidal_currents.py or Tides_Amp_ROMS.py). Treat this as a current
    speed magnitude proxy, not a rigorous ellipse parameter, unless
    you've separately confirmed they coincide for this application.
    """
    return float(np.sqrt(u_amplitude**2 + v_amplitude**2))


def decompose_grid_tidal_currents(
    u_eastward: np.ndarray,
    v_northward: np.ndarray,
    times: list,
    mask: np.ndarray,
    *,
    decompose_fn=None,
    lookup_mode: str = CONSTITUENT_LOOKUP_MODE,
    compute_s2: bool = False,
    checkpoint_path: str | Path | None = None,
    checkpoint_every: int = 500,
    progress_every: int = 100,
) -> TidalCurrentField:
    """Run harmonic decomposition on both velocity components at every
    water grid cell, combining into M2 (and optionally S2) current
    speed.

    Parameters
    ----------
    u_eastward, v_northward:
        Velocity component time series, shape (n_time, n_eta, n_xi).
    times:
        List of datetimes, length n_time.
    mask:
        2D water mask (1=water, 0=land).
    decompose_fn:
        Defaults to ``pytides.tide.Tide.decompose`` if not given.
    lookup_mode:
        'index' or 'name' -- see romscope.core.tidal_decomposition
        module docstring. Same caveats apply as for SSH decomposition.
    compute_s2:
        If True, also decompose and combine S2 current speed (the
        original script computed this for the M2 case only --
        ``s2[i,j] = ...`` was commented out -- so this defaults to
        False to match that behaviour exactly).
    checkpoint_path, checkpoint_every, progress_every:
        As in ``decompose_grid_tides``.

    Returns
    -------
    TidalCurrentField. ``s2_speed`` is None unless ``compute_s2=True``.
    """
    if decompose_fn is None:
        from pytides.tide import Tide
        decompose_fn = Tide.decompose

    n_eta, n_xi = mask.shape
    m2_speed = np.full((n_eta, n_xi), np.nan)
    s2_speed = np.full((n_eta, n_xi), np.nan) if compute_s2 else None

    done_cells = set()
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        with open(checkpoint_path) as f:
            checkpoint = json.load(f)
        for key, vals in checkpoint.items():
            i, j = map(int, key.split(","))
            m2_speed[i, j] = vals[0]
            if compute_s2 and len(vals) > 1:
                s2_speed[i, j] = vals[1]
            done_cells.add((i, j))
        print(f"Resumed from checkpoint: {len(done_cells)} cells already done.")

    water_cells = [(i, j) for i in range(n_eta) for j in range(n_xi) if mask[i, j] == 1]
    n_total = len(water_cells)
    n_processed_this_run = 0
    checkpoint_buffer = {}

    for n, (i, j) in enumerate(water_cells):
        if (i, j) in done_cells:
            continue

        u_result = decompose_fn(u_eastward[:, i, j], times)
        v_result = decompose_fn(v_northward[:, i, j], times)

        u_m2_amp, _, u_s2_amp, _ = _extract_m2_s2(u_result, lookup_mode=lookup_mode)
        v_m2_amp, _, v_s2_amp, _ = _extract_m2_s2(v_result, lookup_mode=lookup_mode)

        m2_speed[i, j] = current_speed_from_uv(u_m2_amp, v_m2_amp)
        row = [m2_speed[i, j]]
        if compute_s2:
            s2_speed[i, j] = current_speed_from_uv(u_s2_amp, v_s2_amp)
            row.append(s2_speed[i, j])

        n_processed_this_run += 1
        if checkpoint_path is not None:
            checkpoint_buffer[f"{i},{j}"] = row

        if progress_every and n_processed_this_run % progress_every == 0:
            print(f"Decomposed {n+1}/{n_total} water cells "
                  f"({n_processed_this_run} this run)...")

        if checkpoint_path is not None and n_processed_this_run % checkpoint_every == 0:
            _save_checkpoint(checkpoint_path, checkpoint_buffer)

    if checkpoint_path is not None and checkpoint_buffer:
        _save_checkpoint(checkpoint_path, checkpoint_buffer)

    return TidalCurrentField(m2_speed=m2_speed, s2_speed=s2_speed)


def _save_checkpoint(checkpoint_path, new_entries: dict) -> None:
    existing = {}
    if Path(checkpoint_path).exists():
        with open(checkpoint_path) as f:
            existing = json.load(f)
    existing.update(new_entries)
    with open(checkpoint_path, "w") as f:
        json.dump(existing, f)
