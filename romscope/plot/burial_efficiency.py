"""
Seasonal (and annual) carbon burial efficiency maps.

Reproduces the per-season + annual panels from
`Carbon_storage_by_season.py`. Unlike the oxic remineralization
spatial module, this script's figure (per the source PDF) combines
all 5 panels (4 seasons + annual) into one assembled image with a
shared colorbar -- so here romscope DOES assemble the full layout in
Python, rather than leaving it to PowerPoint.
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

DEFAULT_BOUNDS = [0, 0.1, 0.2, 0.3, 0.4]


def plot_burial_efficiency_panel(
    grid: GridData,
    field: np.ndarray,
    label: str,
    *,
    lon_min: float = -3.2,
    lon_max: float = 10.0,
    lat_min: float = 51.0,
    lat_max: float = 59.0,
    bounds: list[float] = DEFAULT_BOUNDS,
    cmap=None,
    show_label: bool = True,
    coastline_resolution: str = "50m",
    colorbar_orientation: str = "vertical",
    figsize: tuple[float, float] = (8, 8),
):
    """Plot a single burial efficiency panel (one season, or 'Annual').

    Parameters
    ----------
    grid:
        Output of ``romscope.io.burial_efficiency.load_grid``.
    field:
        2D burial efficiency field for this panel.
    label:
        Panel label (season name or 'Annual'), drawn as an in-panel
        text box if ``show_label`` is True.
    lon_min, lon_max, lat_min, lat_max:
        Map extent. Defaults match the original script's domain.
    bounds:
        Colour scale boundaries (default 0-0.4 in steps of 0.1,
        matching the original).
    cmap:
        Colormap. Defaults to ``cmocean.cm.solar_r`` (the original
        script's final choice -- it briefly considered ``cm.jet``
        in a comment but settled on solar_r).
    show_label:
        Draw the in-panel label box.

    Returns
    -------
    (fig, ax)
    """
    if cmap is None:
        import cmocean.cm as cmocean_cm
        cmap = cmocean_cm.solar_r

    fig, ax, cax, _ = setup_map_axes(
        lon_min, lon_max, lat_min, lat_max,
        coastline_resolution=coastline_resolution,
        colorbar_orientation=colorbar_orientation,
        figsize=figsize,
    )

    data_crs = ccrs.PlateCarree()
    norm = BoundaryNorm(bounds, cmap.N)

    var = np.array(field, dtype=float, copy=True)
    var[var > bounds[-1]] = bounds[-1] - 0.1

    ax.contourf(grid.lon, grid.lat, var, levels=bounds, cmap=cmap, norm=norm, transform=data_crs)

    if cax is not None:
        ColorbarBase(cax, cmap=cmap, boundaries=bounds, orientation="vertical", norm=norm)

    if show_label:
        ax.text(
            0.95, 0.05, label, transform=ax.transAxes,
            fontsize=12, ha="right", va="bottom",
        )

    return fig, ax


def plot_burial_efficiency_grid(
    grid: GridData,
    burial_efficiency: dict[str, np.ndarray],
    *,
    season_order: tuple[str, ...] = ("Winter", "Spring", "Summer", "Autumn"),
    bounds: list[float] = DEFAULT_BOUNDS,
    cmap=None,
    lon_min: float = -3.2,
    lon_max: float = 10.0,
    lat_min: float = 51.0,
    lat_max: float = 59.0,
    coastline_resolution: str = "50m",
):
    """Assemble the full 2x2-seasonal + Annual layout in one figure
    with a shared colorbar, matching the original PDF's combined
    panel arrangement (4 small seasonal maps on the left, one larger
    Annual map on the right, one shared colorbar).

    Parameters
    ----------
    grid:
        Output of ``romscope.io.burial_efficiency.load_grid``.
    burial_efficiency:
        dict with keys 'Winter','Spring','Summer','Autumn','Annual'
        (output of ``extract_seasonal_burial_fields``).
    season_order:
        Order of the 4 small seasonal panels (top-left, top-right,
        bottom-left, bottom-right).
    bounds, cmap, lon_min/max, lat_min/max, coastline_resolution:
        As in ``plot_burial_efficiency_panel``.

    Returns
    -------
    (fig, axes) -- axes is a dict keyed by panel label.
    """
    if cmap is None:
        import cmocean.cm as cmocean_cm
        cmap = cmocean_cm.solar_r

    data_crs = ccrs.PlateCarree()
    norm = BoundaryNorm(bounds, cmap.N)
    projection = ccrs.TransverseMercator(central_longitude=3.0, central_latitude=51.5)

    fig = plt.figure(figsize=(16, 10))
    axes = {}

    # 2x2 grid of small seasonal panels on the left half, Annual large on the right.
    seasonal_positions = {
        season_order[0]: [0.05, 0.52, 0.20, 0.40],
        season_order[1]: [0.27, 0.52, 0.20, 0.40],
        season_order[2]: [0.05, 0.08, 0.20, 0.40],
        season_order[3]: [0.27, 0.08, 0.20, 0.40],
    }
    annual_position = [0.52, 0.08, 0.38, 0.84]
    cbar_position = [0.92, 0.08, 0.02, 0.84]

    for season, rect in seasonal_positions.items():
        ax = fig.add_axes(rect, projection=projection)
        ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=data_crs)
        ax.coastlines(resolution=coastline_resolution, linewidth=0.6)
        var = np.clip(burial_efficiency[season], None, bounds[-1] - 0.1)
        ax.contourf(grid.lon, grid.lat, var, levels=bounds, cmap=cmap, norm=norm, transform=data_crs)
        ax.text(0.95, 0.05, season, transform=ax.transAxes, fontsize=11, ha="right", va="bottom")
        axes[season] = ax

    ax_annual = fig.add_axes(annual_position, projection=projection)
    ax_annual.set_extent([lon_min, lon_max, lat_min, lat_max], crs=data_crs)
    ax_annual.coastlines(resolution=coastline_resolution, linewidth=0.6)
    var_annual = np.clip(burial_efficiency["Annual"], None, bounds[-1] - 0.1)
    ax_annual.contourf(grid.lon, grid.lat, var_annual, levels=bounds, cmap=cmap, norm=norm, transform=data_crs)
    ax_annual.text(0.95, 0.05, "Annual", transform=ax_annual.transAxes, fontsize=13, ha="right", va="bottom")
    axes["Annual"] = ax_annual

    cax = fig.add_axes(cbar_position)
    ColorbarBase(cax, cmap=cmap, boundaries=bounds, orientation="vertical", norm=norm)

    return fig, axes
