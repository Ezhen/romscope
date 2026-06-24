"""
Tidal constituent amplitude maps -- source-agnostic.

Merges the plotting logic from `Tides_Amp_TPXO.py` and
`Tides_Amp_ROMS.py`, which were identical apart from their data
source (pre-computed TPXO vs ROMS harmonic decomposition). Both now
produce a `romscope.core.tidal_decomposition.TidalConstituentField`,
which this module plots without caring where it came from.
"""

from __future__ import annotations

import cartopy.crs as ccrs
import cmocean.cm as cmocean_cm
import matplotlib as mpl
import numpy as np
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import Normalize

from romscope.core.tidal_decomposition import TidalConstituentField
from romscope.core.types import GridData
from romscope.plot.basemap_cartopy import setup_map_axes


def _phase_contour_fmt(x: float) -> str:
    """Tick label formatter for phase contour lines -- ported from
    the original scripts' `fmt` function (drops a trailing '.0')."""
    s = f"{x:.1f}"
    if s.endswith("0"):
        s = f"{x:.0f}"
    return s


def plot_tidal_amplitude(
    grid: GridData,
    field: TidalConstituentField,
    constituent: str,
    *,
    lon_min: float = -3.0,
    lon_max: float = 10.8,
    lat_min: float = 48.0,
    lat_max: float = 59.6,
    vmax: float | None = None,
    division: float = 0.1,
    show_phase_contours: bool | None = None,
    coastline_resolution: str = "50m",
    figsize: tuple[float, float] = (10, 10),
):
    """Plot one tidal constituent's amplitude map, with optional phase
    contour lines overlaid.

    Parameters
    ----------
    grid:
        Output of ``romscope.io.tides.load_grid``.
    field:
        Output of ``load_tpxo_constituents`` or
        ``load_roms_zeta_and_decompose`` -- same plotting code either
        way.
    constituent:
        'M2' or 'S2'.
    vmax:
        Colour scale maximum. Defaults to 3.0 for M2, 1.5 for S2,
        matching the original scripts' two figures exactly. Pass
        explicitly to override.
    division:
        Colour scale step (default 0.1, matching the original).
    show_phase_contours:
        Whether to overlay phase contour lines. Defaults to True for
        M2 and False for S2 -- matching the original scripts, which
        never plotted S2 phase contours (the S2 phase variable was
        never even loaded; see romscope.io.tides.load_tpxo_constituents).
        Pass True explicitly for S2 if you have real S2 phase data and
        want it shown (not possible with the TPXO loader as ported,
        since it doesn't read S2 phase -- only with a ROMS-decomposed
        field, which does have s2_phase populated).
    coastline_resolution:
        Natural Earth scale for coastlines.

    Returns
    -------
    (fig, ax)
    """
    constituent = constituent.upper()
    if constituent == "M2":
        amplitude, phase = field.m2_amplitude, field.m2_phase
        default_vmax = 3.0
    elif constituent == "S2":
        amplitude, phase = field.s2_amplitude, field.s2_phase
        default_vmax = 1.5
    else:
        raise ValueError(f"constituent must be 'M2' or 'S2', got {constituent!r}")

    if vmax is None:
        vmax = default_vmax
    if show_phase_contours is None:
        show_phase_contours = constituent == "M2"

    vmin = 0.0
    bounds = np.arange(vmin, vmax + division, division)
    cmap = cmocean_cm.amp
    norm = Normalize(vmin=vmin, vmax=vmax)

    fig, ax, cax, _ = setup_map_axes(
        lon_min, lon_max, lat_min, lat_max,
        coastline_resolution=coastline_resolution,
        colorbar_orientation="vertical",
        figsize=figsize,
    )
    ColorbarBase(
        cax, cmap=cmap, norm=norm, boundaries=bounds,
        ticks=np.linspace(vmin, vmax, 7), orientation="vertical",
    )

    data_crs = ccrs.PlateCarree()
    amp = np.array(amplitude, dtype=float, copy=True)
    amp[amp > vmax] = vmax

    ax.contourf(grid.lon, grid.lat, amp, levels=bounds, cmap=cmap, transform=data_crs)

    if show_phase_contours and phase is not None and not np.all(np.isnan(phase)):
        cs = ax.contour(
            grid.lon, grid.lat, phase, np.linspace(0, 360, 13),
            colors="black", linewidths=1, transform=data_crs,
        )
        ax.clabel(cs, cs.levels, inline=True, fmt=_phase_contour_fmt, fontsize=7)

    return fig, ax
