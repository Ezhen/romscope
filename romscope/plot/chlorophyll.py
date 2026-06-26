"""
Side-by-side CMEMS (satellite) vs ROMS (model) chlorophyll maps.

Reproduces the two-panel-per-season figure shared by
`chlorophyll_roms_only.py` and `chlorophyll_cmems.py`.
"""

from __future__ import annotations

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmocean.cm as cmocean_cm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import BoundaryNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable

DEFAULT_BOUNDS = [0, 0.5, 1, 2, 3, 4, 5]


def plot_chlorophyll_comparison(
    cmems_lon: np.ndarray,
    cmems_lat: np.ndarray,
    cmems_chl: np.ndarray,
    roms_lon: np.ndarray,
    roms_lat: np.ndarray,
    roms_chl: np.ndarray,
    roms_mask: np.ndarray | None = None,
    *,
    lon_min: float = -3.0,
    lon_max: float = 10.8,
    lat_min: float = 48.0,
    lat_max: float = 59.6,
    bounds: list[float] = DEFAULT_BOUNDS,
    alpha: float = 0.6,
    draw_cmems_domain_outline: bool = True,
    coastline_resolution: str = "50m",
    figsize: tuple[float, float] = (16, 10),
):
    """Plot CMEMS satellite chlorophyll (left) and ROMS-derived
    chlorophyll (right) side by side, with a shared colorbar.

    Parameters
    ----------
    cmems_lon, cmems_lat:
        1D CMEMS native grid coordinates.
    cmems_chl:
        2D CMEMS chlorophyll field for one season.
    roms_lon, roms_lat:
        2D ROMS curvilinear grid coordinates.
    roms_chl:
        2D ROMS-derived chlorophyll field for one season.
    roms_mask:
        Optional ROMS land mask (1=water, 0=land) -- if given, land
        cells are set to NaN before plotting (matches the original's
        ``algae[mask0==0]=nan``).
    bounds:
        Colour scale boundaries (default 0, 0.5, 1, 2, 3, 4, 5 --
        matches the original exactly; note the non-uniform steps).
    alpha:
        Fill transparency (default 0.6, matching the original).
    draw_cmems_domain_outline:
        Draw a black rectangle outlining the CMEMS subregion's extent
        on its own panel (matches the original's ``image()`` helper
        function, which drew this outline -- though note that helper
        was defined but never actually called in either source
        script; included here as a real, working option since it's
        a reasonable thing to want, not because the original used it).

    Returns
    -------
    (fig, axes) -- axes is (ax_cmems, ax_roms).
    """
    cmap = cmocean_cm.algae
    norm = BoundaryNorm(bounds, cmap.N)
    projection = ccrs.Mercator(central_longitude=0.0)
    data_crs = ccrs.PlateCarree()

    fig, (ax_cmems, ax_roms) = plt.subplots(
        nrows=1, ncols=2, figsize=figsize,
        subplot_kw={"projection": projection},
    )

    for ax in (ax_cmems, ax_roms):
        ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=data_crs)
        ax.add_feature(cfeature.COASTLINE.with_scale(coastline_resolution), linewidth=0.8)

    cmems_field = np.array(cmems_chl, dtype=float, copy=True)
    cmems_field[cmems_field > bounds[-1]] = bounds[-1] - 0.01
    cmems_field[cmems_field < bounds[0]] = bounds[0] + 0.01
    cmems_lon2d, cmems_lat2d = np.meshgrid(cmems_lon, cmems_lat)
    ax_cmems.contourf(
        cmems_lon2d, cmems_lat2d, cmems_field, levels=bounds, cmap=cmap, norm=norm,
        alpha=alpha, transform=data_crs, transform_first=True,
    )

    if draw_cmems_domain_outline:
        corners_lon = [cmems_lon2d[0, 0], cmems_lon2d[0, -1], cmems_lon2d[-1, -1], cmems_lon2d[-1, 0], cmems_lon2d[0, 0]]
        corners_lat = [cmems_lat2d[0, 0], cmems_lat2d[0, -1], cmems_lat2d[-1, -1], cmems_lat2d[-1, 0], cmems_lat2d[0, 0]]
        ax_cmems.plot(corners_lon, corners_lat, color="black", linewidth=1.0, transform=data_crs)

    roms_field = np.array(roms_chl, dtype=float, copy=True)
    if roms_mask is not None:
        roms_field = np.where(roms_mask == 0, np.nan, roms_field)
    roms_field[roms_field > bounds[-1]] = bounds[-1] - 0.01
    roms_field[roms_field < bounds[0]] = bounds[0] + 0.01
    ax_roms.contourf(
        roms_lon, roms_lat, roms_field, levels=bounds, cmap=cmap, norm=norm,
        alpha=alpha, transform=data_crs, transform_first=True,
    )

    cax = make_axes_locatable(ax_roms).append_axes("right", size=0.4, pad=0.6, axes_class=plt.Axes)
    ColorbarBase(cax, cmap=cmap, norm=norm, boundaries=bounds, orientation="vertical")

    return fig, (ax_cmems, ax_roms)
