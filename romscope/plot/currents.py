"""
Tidal current speed maps -- source-agnostic (TPXO or ROMS).

Refactored from `Tidal_currents.py`.
"""

from __future__ import annotations

import cartopy.crs as ccrs
import cmocean.cm as cmocean_cm
import numpy as np
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import Normalize

from romscope.core.tidal_decomposition import TidalCurrentField
from romscope.core.types import GridData
from romscope.plot.basemap_cartopy import setup_map_axes

DEFAULT_VMAX = 3.0
DEFAULT_DIVISION = 0.3


def plot_tidal_current_speed(
    grid: GridData,
    field: TidalCurrentField,
    constituent: str = "M2",
    *,
    lon_min: float = -4.0,
    lon_max: float = 10.8,
    lat_min: float = 48.5,
    lat_max: float = 59.6,
    vmax: float = DEFAULT_VMAX,
    division: float = DEFAULT_DIVISION,
    show_label: str | None = None,
    coastline_resolution: str = "50m",
    figsize: tuple[float, float] = (8, 9),
):
    """Plot one constituent's tidal current speed map.

    Parameters
    ----------
    grid:
        Output of ``romscope.io.currents.load_grid``.
    field:
        Output of ``load_tpxo_current_speed`` or
        ``load_roms_uv_and_decompose``.
    constituent:
        'M2' or 'S2'. Raises if 'S2' is requested but
        ``field.s2_speed`` is None (not computed) -- matches the
        original script's default of only ever plotting M2.
    vmax, division:
        Colour scale max and step (default 0.0-3.0 by 0.3, matching
        the original).
    show_label:
        Optional in-panel label (e.g. 'A'/'B' to match a specific
        figure's panel labelling convention).

    Returns
    -------
    (fig, ax)
    """
    constituent = constituent.upper()
    if constituent == "M2":
        speed = field.m2_speed
    elif constituent == "S2":
        if field.s2_speed is None:
            raise ValueError(
                "field.s2_speed is None -- S2 current speed wasn't computed "
                "(matches the original script's default; pass compute_s2=True "
                "to the ROMS loader, or check the TPXO file has an S2 entry, "
                "if you need it)."
            )
        speed = field.s2_speed
    else:
        raise ValueError(f"constituent must be 'M2' or 'S2', got {constituent!r}")

    cmap = cmocean_cm.speed
    norm = Normalize(vmin=0.0, vmax=vmax)
    bounds = np.arange(0.0, vmax + division, division)

    fig, ax, cax, _ = setup_map_axes(
        lon_min, lon_max, lat_min, lat_max,
        coastline_resolution=coastline_resolution,
        colorbar_orientation="vertical",
        figsize=figsize,
    )
    ColorbarBase(
        cax, cmap=cmap, norm=norm, boundaries=bounds,
        ticks=np.linspace(0.0, vmax, 7), orientation="vertical",
    )

    data_crs = ccrs.PlateCarree()
    var = np.array(speed, dtype=float, copy=True)
    var[var == 0] = np.nan  # matches the original's a[a==0]=nan (land/no-data sentinel)
    var[var > vmax] = vmax

    ax.contourf(grid.lon, grid.lat, var, levels=bounds, cmap=cmap, transform=data_crs)

    if show_label:
        ax.text(
            0.92, 0.06, show_label, transform=ax.transAxes,
            fontsize=13, ha="center", va="center",
            bbox=dict(boxstyle="circle", facecolor="white", edgecolor="black"),
        )

    return fig, ax
