"""
MLD-by-month maps: CMEMS, ROMS no-wave, ROMS wave.

Reproduces the per-month panels from `Stratificationby_by_month.py`.
"""

from __future__ import annotations

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import BoundaryNorm

from romscope.plot.basemap_cartopy import setup_map_axes

DEFAULT_BOUNDS = [0, 10, 20, 30, 40, 50, 60, 80, 100, 120, 150, 200]


def plot_mld_panel(
    lon: np.ndarray,
    lat: np.ndarray,
    mld: np.ndarray,
    label: str | None = None,
    *,
    lon_min: float = -3.0,
    lon_max: float = 10.0,
    lat_min: float = 50.0,
    lat_max: float = 59.0,
    bounds: list[float] = DEFAULT_BOUNDS,
    coastline_resolution: str = "50m",
    figsize: tuple[float, float] = (10, 8),
):
    """Plot one MLD field (CMEMS or ROMS, one month) as a filled
    contour map.

    Parameters
    ----------
    lon, lat:
        2D coordinates matching ``mld``'s grid.
    mld:
        2D mixed layer depth field (metres).
    label:
        Optional in-panel label (e.g. the month name).
    bounds:
        Colour scale boundaries (default matches the original's
        irregular [0,10,...,80,100,120,150,200]).

    Returns
    -------
    (fig, ax)
    """
    cmap = cm.jet
    norm = BoundaryNorm(bounds, cmap.N)

    fig, ax, cax, _ = setup_map_axes(
        lon_min, lon_max, lat_min, lat_max,
        coastline_resolution=coastline_resolution,
        colorbar_orientation="vertical",
        figsize=figsize,
    )
    ColorbarBase(cax, cmap=cmap, norm=norm, boundaries=bounds, orientation="vertical")

    data_crs = ccrs.PlateCarree()
    var = np.array(mld, dtype=float, copy=True)
    var[var > bounds[-1]] = bounds[-1] - 0.01
    var[var < bounds[0]] = bounds[0] + 0.01

    ax.contourf(lon, lat, var, levels=bounds, cmap=cmap, norm=norm, transform=data_crs, transform_first=True)

    if label:
        ax.text(0.05, 0.05, label, transform=ax.transAxes, fontsize=13, ha="left", va="bottom")

    return fig, ax


def plot_mld_month_grid(
    fields_by_month: dict[str, np.ndarray],
    lon: np.ndarray,
    lat: np.ndarray,
    *,
    lon_min: float = -3.0,
    lon_max: float = 10.0,
    lat_min: float = 50.0,
    lat_max: float = 59.0,
    bounds: list[float] = DEFAULT_BOUNDS,
    month_order: tuple[str, ...] = ("February", "May", "August", "November"),
    coastline_resolution: str = "50m",
):
    """Assemble a 2x2 grid of MLD-by-month panels with one shared
    colorbar, matching the source PDF's panel B layout.

    Parameters
    ----------
    fields_by_month:
        dict mapping month name -> 2D MLD field, same grid for all.
    lon, lat:
        2D coordinates shared by all fields.
    month_order:
        Panel arrangement order (top-left, top-right, bottom-left,
        bottom-right) -- default matches the source PDF
        (February/May top row, August/November bottom row).

    Returns
    -------
    (fig, axes) -- axes is a dict keyed by month name.
    """
    cmap = cm.jet
    norm = BoundaryNorm(bounds, cmap.N)
    projection = ccrs.TransverseMercator(central_longitude=3.0, central_latitude=51.5)
    data_crs = ccrs.PlateCarree()

    fig = plt.figure(figsize=(10, 10))
    axes = {}
    positions = {
        month_order[0]: [0.05, 0.52, 0.42, 0.42],
        month_order[1]: [0.50, 0.52, 0.42, 0.42],
        month_order[2]: [0.05, 0.06, 0.42, 0.42],
        month_order[3]: [0.50, 0.06, 0.42, 0.42],
    }

    for month, rect in positions.items():
        ax = fig.add_axes(rect, projection=projection)
        ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=data_crs)
        ax.coastlines(resolution=coastline_resolution, linewidth=0.6)

        var = np.array(fields_by_month[month], dtype=float, copy=True)
        var[var > bounds[-1]] = bounds[-1] - 0.01
        var[var < bounds[0]] = bounds[0] + 0.01

        ax.contourf(lon, lat, var, levels=bounds, cmap=cmap, norm=norm, transform=data_crs, transform_first=True)
        ax.text(0.05, 0.05, month, transform=ax.transAxes, fontsize=11, ha="left", va="bottom")
        axes[month] = ax

    cax = fig.add_axes([0.94, 0.06, 0.02, 0.88])
    ColorbarBase(cax, cmap=cmap, norm=norm, boundaries=bounds, orientation="vertical")

    return fig, axes
