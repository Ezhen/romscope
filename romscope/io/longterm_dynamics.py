"""
ROMS long-term domain-averaged dynamics extraction (shallow vs deep).

Reads depth-integrated primary production, depth-weighted mean
temperature, and a sequestration-related diagnostic (boxcon_04),
domain-averaged separately over shallow and deep regions of the grid
(split by a bathymetric depth threshold), at every output timestep
across a set of simulation years.

Refactored from `Long-term-dynamics_Shallow_and_Deep.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

# ROMS default time origin (MJD-like reference used in this model setup).
ROMS_TIME_ORIGIN = datetime(1858, 11, 17, 0, 0, 0)

# Meteorological seasons by calendar month.
SEASON_BY_MONTH = {
    **{m: "Winter" for m in (12, 1, 2)},
    **{m: "Spring" for m in (3, 4, 5)},
    **{m: "Summer" for m in (6, 7, 8)},
    **{m: "Autumn" for m in (9, 10, 11)},
}
SEASON_ORDER = ("Winter", "Spring", "Summer", "Autumn")

DEFAULT_DEPTH_THRESHOLD_M = 150.0


def roms_time_to_datetime(seconds_since_origin: float) -> datetime:
    """Convert a ROMS ocean_time value (seconds since ROMS_TIME_ORIGIN)
    to a datetime."""
    return ROMS_TIME_ORIGIN + timedelta(seconds=float(seconds_since_origin))


@dataclass
class DepthMasks:
    """Shallow/deep domain masks derived from bathymetry, NaN outside
    each region's depth range (and over land), 1.0 inside.

    Naming follows the convention used consistently elsewhere in this
    script family (Long-term-dynamics_Seasonal.py,
    Long-term-dynamics_Annual.py): shallow keeps h <= threshold, deep
    keeps h >= threshold. Note: the original
    Long-term-dynamics_Shallow_and_Deep.py had these two labels swapped
    on its output variables (pp_deep was computed with the shallow
    mask and vice versa) -- confirmed against the sibling scripts'
    consistent convention and the physical expectation that shallow
    coastal water has a wider seasonal temperature range than deep
    offshore water. Fixed here; see romscope README for the comparison
    that confirmed it.
    """

    shallow: np.ndarray
    deep: np.ndarray


def compute_depth_masks(
    mask_rho: np.ndarray,
    h: np.ndarray,
    depth_threshold_m: float = DEFAULT_DEPTH_THRESHOLD_M,
) -> DepthMasks:
    """Build shallow (h <= threshold) and deep (h >= threshold) masks,
    NaN over land and outside each region, 1.0 elsewhere.
    """
    shallow = np.array(mask_rho, dtype=float, copy=True)
    deep = np.array(mask_rho, dtype=float, copy=True)
    shallow[h > depth_threshold_m] = np.nan
    deep[h < depth_threshold_m] = np.nan
    shallow[shallow == 0] = np.nan
    deep[deep == 0] = np.nan
    return DepthMasks(shallow=shallow, deep=deep)


def compute_layer_thickness_weights(cs_w: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute sigma-layer thickness fractions and absolute thicknesses.

    Parameters
    ----------
    cs_w:
        ROMS stretched vertical coordinate at layer interfaces
        (w-points), length n_layers + 1, running e.g. -1 (bottom) to 0
        (surface).
    h:
        Bathymetry (2D, total water column depth, metres).

    Returns
    -------
    (csw, v):
        csw -- fractional thickness per layer (1D, length n_layers,
        sums to ~1.0).
        v -- absolute thickness per layer per grid cell (3D,
        [n_layers, eta, xi], metres) = h * csw, broadcast over the
        spatial dimensions.
    """
    csw = cs_w[1:] - cs_w[:-1]
    v = h * csw[:, np.newaxis, np.newaxis]
    return csw, v


@dataclass
class LongTermDynamicsTimeseries:
    """Per-timestep domain-averaged diagnostics, shallow and deep,
    across all processed years."""

    season: list[str]  # one of SEASON_ORDER, per timestep
    pp_shallow: np.ndarray
    pp_deep: np.ndarray
    temp_shallow: np.ndarray
    temp_deep: np.ndarray
    seq_shallow: np.ndarray
    seq_deep: np.ndarray


def extract_longterm_dynamics(
    years: list[int],
    path_template_dia: str,
    path_template_his: str,
    path_template_avg: str,
    *,
    depth_threshold_m: float = DEFAULT_DEPTH_THRESHOLD_M,
    pp_variable: str = "P_Production",
    sequestration_variable: str = "boxcon_04",
    seconds_per_month: float = 86400.0 * 30,
) -> LongTermDynamicsTimeseries:
    """Extract shallow/deep domain-averaged primary production, mean
    temperature, and a sequestration diagnostic, at every output
    timestep across the given years.

    Parameters
    ----------
    years:
        Simulation years to process, in order.
    path_template_dia, path_template_his, path_template_avg:
        Format strings with a single ``{year}`` placeholder, pointing
        at the DIA (diagnostics, P_Production), HIS (history,
        boxcon_04), and AVG (averages, temp) ROMS output files for
        each year.
    depth_threshold_m:
        Bathymetric threshold splitting shallow vs deep (metres).
    pp_variable:
        Primary production variable name in the DIA file.
    sequestration_variable:
        Sequestration-related diagnostic variable name in the HIS file
        (e.g. 'boxcon_04').
    seconds_per_month:
        Conversion factor applied to the sequestration variable
        (assumed to be a per-second rate in the source file; the
        original script's ``* 86400 * 30`` converts to a per-30-day
        -- i.e. approximately monthly -- total). This is a unit
        convention from the source script, not a universal constant;
        confirm against your BGC module's actual output units if
        reusing this for a different variable.

    Returns
    -------
    LongTermDynamicsTimeseries with one entry per (year, timestep)
    pair across all processed years, concatenated in year order.
    """
    season, pp_shallow, pp_deep = [], [], []
    temp_shallow, temp_deep = [], []
    seq_shallow, seq_deep = [], []

    masks: DepthMasks | None = None
    csw: np.ndarray | None = None
    v: np.ndarray | None = None

    for year in years:
        dia_path = path_template_dia.format(year=year)
        his_path = path_template_his.format(year=year)
        avg_path = path_template_avg.format(year=year)

        with Dataset(dia_path, "r") as nc_dia, \
             Dataset(his_path, "r") as nc_his, \
             Dataset(avg_path, "r") as nc_avg:

            if masks is None:
                cs_w = np.asarray(nc_dia.variables["Cs_w"][:])
                h = np.asarray(nc_dia.variables["h"][:])
                mask_rho = np.asarray(nc_dia.variables["mask_rho"][:])
                csw, v = compute_layer_thickness_weights(cs_w, h)
                masks = compute_depth_masks(mask_rho, h, depth_threshold_m)

            n_time = len(nc_dia.variables["ocean_time"])
            for i in range(n_time):
                dt = roms_time_to_datetime(nc_dia.variables["ocean_time"][i])
                season.append(SEASON_BY_MONTH[dt.month])

                pp_vol = np.nansum(v * nc_dia.variables[pp_variable][i], axis=0)
                temp_vol = np.nansum(csw[:, np.newaxis, np.newaxis] * nc_avg.variables["temp"][i], axis=0)
                seq_vol = np.nansum(nc_his.variables[sequestration_variable][i], axis=0) * seconds_per_month

                pp_shallow.append(np.nanmean(pp_vol * masks.shallow))
                pp_deep.append(np.nanmean(pp_vol * masks.deep))

                temp_shallow.append(np.nanmean(temp_vol * masks.shallow))
                temp_deep.append(np.nanmean(temp_vol * masks.deep))

                seq_shallow.append(np.nanmean(seq_vol * masks.shallow))
                seq_deep.append(np.nanmean(seq_vol * masks.deep))

    return LongTermDynamicsTimeseries(
        season=season,
        pp_shallow=np.array(pp_shallow),
        pp_deep=np.array(pp_deep),
        temp_shallow=np.array(temp_shallow),
        temp_deep=np.array(temp_deep),
        seq_shallow=np.array(seq_shallow),
        seq_deep=np.array(seq_deep),
    )
