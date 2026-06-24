"""
Shared cartopy map-axes setup.

Replaces the old plotbcz.grid_instance Basemap helper. Used by every
romscope plot module that draws on a geographic map (grid_extent,
mud_content, future sections/timeseries-on-map plots).
"""

from __future__ import annotations

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

COASTLINE_RESOLUTION = "50m"  # Natural Earth scale; '10m' renders much slower


def setup_map_axes(
    lon_min: float,
    lon_max: float,
    lat_min: float,
    lat_max: float,
    central_longitude: float = 3.0,
    central_latitude: float = 51.5,
    coastline_resolution: str = COASTLINE_RESOLUTION,
    colorbar_orientation: str = "vertical",
    figsize: tuple[float, float] = (11, 11),
    draw_rivers: bool = True,
):
    """Set up a cartopy map figure/axes with coastlines, borders, an
    optional colorbar axis, and gridlines.

    Parameters
    ----------
    lon_min, lon_max, lat_min, lat_max:
        Map extent in degrees.
    central_longitude, central_latitude:
        Transverse Mercator projection origin.
    coastline_resolution:
        Natural Earth scale: '10m', '50m', or '110m'.
    colorbar_orientation:
        'vertical', 'horizontal', or 'none'.
    draw_rivers:
        Whether to draw the Natural Earth rivers layer. Disable for
        plots that already overlay model river-mouth markers and don't
        need the (coarse, often misaligned) NE river lines.

    Returns
    -------
    (fig, ax, cax, projection) -- cax is None if colorbar_orientation
    is 'none'.

    Notes
    -----
    Requires Natural Earth shapefiles to be cached locally (cartopy
    downloads them from GitHub on first use). On clusters without
    general internet egress, pre-cache from a machine that has it and
    rsync ~/.local/share/cartopy/ across -- see project README.
    """
    projection = ccrs.TransverseMercator(
        central_longitude=central_longitude,
        central_latitude=central_latitude,
    )
    fig = plt.figure(figsize=figsize)
    ax = fig.add_axes([0.1, 0.1, 0.8, 0.8], projection=projection)
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.COASTLINE.with_scale(coastline_resolution), linewidth=0.8)
    ax.add_feature(cfeature.BORDERS.with_scale(coastline_resolution), linewidth=0.6)
    if draw_rivers:
        ax.add_feature(cfeature.RIVERS.with_scale(coastline_resolution), edgecolor="b")

    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="gray", alpha=0.5)
    gl.top_labels = False
    gl.right_labels = colorbar_orientation == "vertical"

    cax = None
    if colorbar_orientation == "vertical":
        cax = make_axes_locatable(ax).append_axes("right", size=0.4, pad=0.6, axes_class=plt.Axes)
    elif colorbar_orientation == "horizontal":
        cax = make_axes_locatable(ax).append_axes("bottom", size=0.4, pad=0.6, axes_class=plt.Axes)
    elif colorbar_orientation != "none":
        raise ValueError(
            f"colorbar_orientation must be 'vertical', 'horizontal', or "
            f"'none', got {colorbar_orientation!r}"
        )

    return fig, ax, cax, projection
