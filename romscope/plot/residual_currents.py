"""
Residual (time-mean) current speed + direction maps.

Filled contour of current speed with a quiver overlay showing
direction, matching `Residual_currents.py`'s combined
contourf+quiver style.
"""

from __future__ import annotations

import cartopy.crs as ccrs
import cmocean.cm as cmocean_cm
import numpy as np
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import Normalize

from romscope.core.types import GridData
from romscope.plot.basemap_cartopy import setup_map_axes

DEFAULT_SPEED_MAX = 0.08  # m/s, matches the original script's var_max


def plot_residual_currents(
    grid: GridData,
    u: np.ndarray,
    v: np.ndarray,
    *,
    lon_min: float = -3.0,
    lon_max: float = 10.0,
    lat_min: float = 50.5,
    lat_max: float = 59.0,
    speed_max: float = DEFAULT_SPEED_MAX,
    n_colorbar_steps: int = 10,
    clip_component_at_half_max: bool = True,
    quiver_edge_trim_start: int = 5,
    quiver_edge_trim_end: int = 6,
    quiver_stride: int = 6,
    quiver_scale: float = 1.0,
    quiver_color: str = "black",
    quiver_color_by_speed: bool = False,
    quiver_cmap=None,
    coastline_resolution: str = "50m",
    figsize: tuple[float, float] = (10, 10),
):
    """Plot residual current speed (filled contour) with direction
    arrows (quiver) overlaid.

    Parameters
    ----------
    grid:
        Output of ``romscope.io.residual_currents.load_grid``.
    u, v:
        2D eastward/northward velocity components (m/s), e.g. one
        entry from ``ResidualCurrentField.u``/``.v``.
    speed_max:
        Colour scale maximum (default 0.08 m/s, matching the
        original). The colorbar is built with sentinel boundaries
        at -10 and +10 beyond [0, speed_max] (matching the original's
        ``boundaries=[-10] + bounds + [10]``) so out-of-range values
        don't distort the visible colour steps.
    n_colorbar_steps:
        Number of colour bins between 0 and speed_max (default 10,
        matching the original's ``division = (var_max-var_min)/10``).
    clip_component_at_half_max:
        If True, clip u and v individually at speed_max/2 before
        computing speed and drawing the quiver (matches the original
        script's "Correction" step -- presumably to avoid a few
        extreme-velocity cells from dominating the arrow scaling or
        producing a misleadingly large local speed value; the
        original has no comment explaining the exact motivation
        beyond "Correction", so treat this as a cosmetic clip rather
        than a physically justified one. Set False to see the raw
        field.)
    quiver_edge_trim_start, quiver_edge_trim_end, quiver_stride:
        Control which grid points get an arrow: skip the first
        ``quiver_edge_trim_start`` and last ``quiver_edge_trim_end``
        points along each axis, then take every ``quiver_stride``-th
        remaining point. Defaults (5, 6, 6) match the original
        script's "working configuration" (``pr=6``) -- it also had
        commented-out denser "testing" configurations (``pr=2``,
        ``pr=4``) for closer inspection at the cost of clutter.
    quiver_scale:
        Matplotlib quiver scale parameter (default 1.0, matching the
        original's "working configuration").
    quiver_color:
        Solid arrow color, used when ``quiver_color_by_speed=False``
        (the default -- matches the original script's visual output
        exactly: solid black arrows).
    quiver_color_by_speed:
        If True, color each arrow by its local current speed instead
        of a solid color, using matplotlib quiver's per-arrow ``C``
        argument. This is a REAL working implementation of what the
        original script's ``linewidth=w[...].flatten()`` appears to
        have been attempting -- but that combination (a per-arrow
        ``linewidth`` array with ``edgecolor='None'``) has no visible
        effect in matplotlib, since ``linewidth`` only strokes an
        arrow's outline, which ``edgecolor='none'`` makes invisible.
        Confirmed by direct test during development; not just an
        assumption. Set this flag to get an actual speed-encoded
        arrow color instead of silently-inert styling.
    quiver_cmap:
        Colormap for speed-colored arrows (only used if
        ``quiver_color_by_speed=True``). Defaults to the same
        ``cmocean.cm.speed`` used for the filled contour, so arrow
        color and background fill agree.

    Returns
    -------
    (fig, ax)
    """
    cmap = cmocean_cm.speed
    division = speed_max / n_colorbar_steps
    bounds = np.arange(0.0, speed_max + division, division)
    norm = Normalize(vmin=0.0, vmax=speed_max)

    fig, ax, cax, _ = setup_map_axes(
        lon_min, lon_max, lat_min, lat_max,
        coastline_resolution=coastline_resolution,
        colorbar_orientation="vertical",
        figsize=figsize,
    )
    cb = ColorbarBase(
        cax, cmap=cmap, norm=norm, boundaries=[-10] + list(bounds) + [10],
        ticks=np.linspace(0.0, speed_max, 6), orientation="vertical",
    )
    cb.ax.set_title("ms-1", fontsize=12)

    data_crs = ccrs.PlateCarree()

    u_plot = np.array(u, dtype=float, copy=True)
    v_plot = np.array(v, dtype=float, copy=True)
    if grid.mask is not None:
        u_plot[grid.mask == 0] = np.nan
        v_plot[grid.mask == 0] = np.nan

    if clip_component_at_half_max:
        half_max = speed_max / 2.0
        u_plot[u_plot > half_max] = half_max
        v_plot[v_plot > half_max] = half_max

    speed = np.sqrt(u_plot**2 + v_plot**2)
    # matches the original's w[w>var_max] = var_max - 0.021 (nudges
    # the very top bin slightly under the true max so it renders as
    # the second-to-last colour rather than potentially clipping into
    # the sentinel boundary)
    speed[speed > speed_max] = speed_max - 0.021

    ax.contourf(grid.lon, grid.lat, speed, levels=bounds, cmap=cmap, alpha=0.65, transform=data_crs)

    sl = (
        slice(quiver_edge_trim_start, -quiver_edge_trim_end, quiver_stride),
        slice(quiver_edge_trim_start, -quiver_edge_trim_end, quiver_stride),
    )

    if quiver_color_by_speed:
        ax.quiver(
            grid.lon[sl], grid.lat[sl], u_plot[sl], v_plot[sl], speed[sl],
            cmap=quiver_cmap or cmap, norm=norm,
            scale=quiver_scale, angles="xy", transform=data_crs,
        )
    else:
        ax.quiver(
            grid.lon[sl], grid.lat[sl], u_plot[sl], v_plot[sl],
            color=quiver_color, scale=quiver_scale, angles="xy",
            edgecolor="none", transform=data_crs,
        )

    return fig, ax
