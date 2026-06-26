"""
Side-by-side CMEMS (satellite) vs ROMS (model) photic depth maps.

Reproduces the two-panel-per-season figure from `Photic_depth.py`:
left panel CMEMS euphotic depth, right panel ROMS photic depth, shared
colorbar, irregular (non-uniform-step) colour boundaries.
"""

from __future__ import annotations

import cartopy.crs as ccrs
import cmocean.cm as cmocean_cm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import BoundaryNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable

# Irregular bounds -- NOT a uniform step (jumps by 20 after 40, by 10
# below it). Ported exactly as given; do not "regularise" this into an
# evenly-spaced scale.
DEFAULT_BOUNDS = [0, 10, 20, 30, 40, 60, 80, 100]


def plot_photic_depth_comparison(
    cmems_lon: np.ndarray,
    cmems_lat: np.ndarray,
    cmems_zeu: np.ndarray,
    roms_lon: np.ndarray,
    roms_lat: np.ndarray,
    roms_photic: np.ndarray,
    *,
    lon_min: float = -3.0,
    lon_max: float = 10.8,
    lat_min: float = 48.0,
    lat_max: float = 59.6,
    bounds: list[float] = DEFAULT_BOUNDS,
    coastline_resolution: str = "50m",
    figsize: tuple[float, float] = (16, 10),
):
    """Plot CMEMS euphotic depth (left) and ROMS photic depth (right)
    side by side, with a shared colorbar.

    Parameters
    ----------
    cmems_lon, cmems_lat:
        1D CMEMS native grid coordinates.
    cmems_zeu:
        2D CMEMS euphotic depth field for one season.
    roms_lon, roms_lat:
        2D ROMS curvilinear grid coordinates.
    roms_photic:
        2D ROMS photic depth field for one season.
    bounds:
        Colour scale boundaries (default irregular: 0,10,20,30,40,60,
        80,100 -- matches the original exactly).

    Returns
    -------
    (fig, axes) -- axes is (ax_cmems, ax_roms).
    """
    import cartopy.feature as cfeature

    cmap = cmocean_cm.solar
    norm = BoundaryNorm(bounds, cmap.N)
    projection = ccrs.TransverseMercator(central_longitude=3.0, central_latitude=52.0)
    data_crs = ccrs.PlateCarree()

    fig, axes = plt.subplots(
        nrows=1, ncols=2, figsize=figsize,
        subplot_kw={"projection": projection},
    )
    ax_cmems, ax_roms = axes

    for ax in (ax_cmems, ax_roms):
        ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=data_crs)
        ax.add_feature(cfeature.COASTLINE.with_scale(coastline_resolution), linewidth=0.8)

    # transform_first=True: without it, this specific projection/extent
    # combination triggers a cartopy/shapely GEOSException
    # ("getX called on empty Point") inside contourf's automatic
    # geometry-clipping path on the cartopy 0.25.0 / shapely 2.1.2
    # versions used during development. transform_first changes the
    # order of operations (transform data points first, then contour
    # in projected space, rather than contouring in source coordinates
    # and transforming the resulting polygons) which avoids the
    # degenerate-geometry path entirely. If you're on different
    # library versions and this isn't needed, it's harmless either way.
    cmems_field = np.array(cmems_zeu, dtype=float, copy=True)
    cmems_field[cmems_field > bounds[-1]] = bounds[-1] - 0.01
    cmems_field[cmems_field < bounds[0]] = bounds[0] + 0.01
    cmems_lon2d, cmems_lat2d = np.meshgrid(cmems_lon, cmems_lat)
    ax_cmems.contourf(
        cmems_lon2d, cmems_lat2d, cmems_field, levels=bounds, cmap=cmap, norm=norm,
        transform=data_crs, transform_first=True,
    )

    roms_field = np.array(roms_photic, dtype=float, copy=True)
    roms_field[roms_field > bounds[-1]] = bounds[-1] - 0.01
    roms_field[roms_field < bounds[0]] = bounds[0] + 0.01
    # NaN-masking (==0) already applied by the io loader; no further
    # masking needed here.
    ax_roms.contourf(
        roms_lon, roms_lat, roms_field, levels=bounds, cmap=cmap, norm=norm,
        transform=data_crs, transform_first=True,
    )

    cax = make_axes_locatable(ax_roms).append_axes(
        "right", size=0.4, pad=0.6, axes_class=plt.Axes,
    )
    ColorbarBase(cax, cmap=cmap, norm=norm, boundaries=bounds, orientation="vertical")

    return fig, (ax_cmems, ax_roms)
