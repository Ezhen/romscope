"""
Seasonal model-vs-satellite SST bias maps.

Reproduces the per-season panels from `SST_bias_satellite_roms.py`
(one map per season, diverging colormap centered at zero bias, with
+-1 C contour lines overlaid).
"""

from __future__ import annotations

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import BoundaryNorm

from romscope.core.types import GridData
from romscope.plot.basemap_cartopy import setup_map_axes

# Belgian Continental Zone boundary, lon/lat -- same constant used
# across other romscope map modules.
BCZ_BOUNDARY_LON = np.array([
    3.36472, 3.36472, 3.36491, 3.17972, 3.13166, 3.10403, 3.02000,
    2.95528, 2.86305, 2.55555, 2.54166, 2.54166, 2.54166, 2.54361,
    2.54298, 2.39028, 2.23973, 2.23812, 2.23812, 2.25333, 2.25333,
    2.48167, 2.53944, 2.53944, 3.08139, 3.21222, 3.29639, 3.35389,
    3.36472, 3.36472,
])
BCZ_BOUNDARY_LAT = np.array([
    51.37361, 51.37361, 51.37268, 51.33611, 51.32416, 51.31485, 51.27638,
    51.24972, 51.21334, 51.09403, 51.09111, 51.09111, 51.09111, 51.09361,
    51.09433, 51.26917, 51.55472, 51.55777, 51.55777, 51.61306, 51.61306,
    51.80500, 51.87000, 51.87000, 51.55167, 51.48472, 51.45000, 51.37944,
    51.37361, 51.37361,
])

DEFAULT_BOUNDS = [-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2]
# Values beyond this range are non-physical for an SST bias and are
# excluded entirely (set NaN) rather than clipped -- matches the
# original's `sst[sst>10]=nan; sst[sst<-10]=nan`.
SANITY_RANGE_C = (-10.0, 10.0)


def plot_seasonal_sst_bias_panel(
    grid: GridData,
    field: np.ndarray,
    label: str,
    *,
    lon_min: float = -3.5,
    lon_max: float = 10.0,
    lat_min: float = 48.5,
    lat_max: float = 59.0,
    bounds: list[float] = DEFAULT_BOUNDS,
    contour_levels: list[float] = (-1, 1),
    show_label: bool = True,
    coastline_resolution: str = "50m",
    figsize: tuple[float, float] = (7, 8),
):
    """Plot one season's ROMS-minus-satellite SST bias map.

    Parameters
    ----------
    grid:
        Output of ``romscope.io.sst_bias.load_grid_from_avg_file`` (or
        any GridData with matching lon/lat).
    field:
        2D bias field (deg C) for this season.
    label:
        Panel label (e.g. season name, or 'A'/'B'/'C'/'D' if matching
        a specific figure's labeling convention).
    bounds:
        Diverging colour scale boundaries (default -2 to 2, matching
        the original).
    contour_levels:
        Bias contour lines to overlay (default +-1 C, matching the
        original's ``m1.contour(..., [-1,1], ...)``).
    show_label:
        Draw the in-panel label box.

    Returns
    -------
    (fig, ax)
    """
    cmap = cm.coolwarm
    norm = BoundaryNorm(bounds, cmap.N)

    fig, ax, cax, _ = setup_map_axes(
        lon_min, lon_max, lat_min, lat_max,
        coastline_resolution=coastline_resolution,
        colorbar_orientation="vertical",
        figsize=figsize,
    )

    data_crs = ccrs.PlateCarree()

    var = np.array(field, dtype=float, copy=True)
    lo, hi = SANITY_RANGE_C
    var[(var > bounds[-1]) & (var < hi)] = bounds[-1] - 0.01
    var[(var < bounds[0]) & (var > lo)] = bounds[0] + 0.01
    var[var > hi] = np.nan
    var[var < lo] = np.nan

    ax.contourf(grid.lon, grid.lat, var, levels=bounds, cmap=cmap, norm=norm, transform=data_crs)
    ax.contour(grid.lon, grid.lat, var, levels=list(contour_levels), cmap=cmap, linewidths=1.0, transform=data_crs)

    ColorbarBase(cax, cmap=cmap, boundaries=bounds, orientation="vertical", norm=norm)

    ax.plot(BCZ_BOUNDARY_LON, BCZ_BOUNDARY_LAT, color="black", linewidth=0.8, transform=data_crs)

    if show_label:
        ax.text(
            0.1, 0.08, label, transform=ax.transAxes,
            fontsize=14, ha="left", va="bottom",
        )

    return fig, ax


def plot_seasonal_sst_bias_row(
    grid: GridData,
    bias: dict[str, np.ndarray],
    *,
    season_order: tuple[str, ...] = ("Winter", "Spring", "Summer", "Autumn"),
    panel_labels: tuple[str, ...] = ("A", "B", "C", "D"),
    bounds: list[float] = DEFAULT_BOUNDS,
    lon_min: float = -3.5,
    lon_max: float = 10.0,
    lat_min: float = 48.5,
    lat_max: float = 59.0,
    coastline_resolution: str = "50m",
):
    """Assemble all 4 seasonal bias panels side by side in one row
    with a shared colorbar, matching the source PDF's combined layout
    (panels labeled A/B/C/D rather than season names).

    Returns
    -------
    (fig, axes) -- axes is a dict keyed by panel_labels.
    """
    cmap = cm.coolwarm
    norm = BoundaryNorm(bounds, cmap.N)
    projection = ccrs.TransverseMercator(central_longitude=3.0, central_latitude=51.5)
    data_crs = ccrs.PlateCarree()

    fig = plt.figure(figsize=(14, 5))
    axes = {}
    n_panels = len(season_order)
    panel_width = 0.20
    gap = 0.01
    left_start = 0.03

    for idx, (season, label) in enumerate(zip(season_order, panel_labels)):
        rect = [left_start + idx * (panel_width + gap), 0.08, panel_width, 0.84]
        ax = fig.add_axes(rect, projection=projection)
        ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=data_crs)
        ax.coastlines(resolution=coastline_resolution, linewidth=0.6)

        var = np.array(bias[season], dtype=float, copy=True)
        lo, hi = SANITY_RANGE_C
        var[(var > bounds[-1]) & (var < hi)] = bounds[-1] - 0.01
        var[(var < bounds[0]) & (var > lo)] = bounds[0] + 0.01
        var[var > hi] = np.nan
        var[var < lo] = np.nan

        ax.contourf(grid.lon, grid.lat, var, levels=bounds, cmap=cmap, norm=norm, transform=data_crs)
        ax.contour(grid.lon, grid.lat, var, levels=[-1, 1], cmap=cmap, linewidths=1.0, transform=data_crs)
        ax.plot(BCZ_BOUNDARY_LON, BCZ_BOUNDARY_LAT, color="black", linewidth=0.8, transform=data_crs)
        ax.text(0.1, 0.05, label, transform=ax.transAxes, fontsize=13, ha="left", va="bottom")
        axes[label] = ax

    cax = fig.add_axes([left_start + n_panels * (panel_width + gap), 0.08, 0.02, 0.84])
    ColorbarBase(cax, cmap=cmap, boundaries=bounds, orientation="vertical", norm=norm)

    return fig, axes
