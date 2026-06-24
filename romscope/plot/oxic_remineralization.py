"""
Seasonal spatial maps of oxygen consumption (oxic remineralization).

Reproduces the per-season panels from `Oxic_remineralization_spatial.py`
-- one map per season, each saved separately (matching how the
original figure was assembled: Python produces the four individual
panels, layout/labeling into a 2x2 grid with shared colorbar done
afterward in PowerPoint).
"""

from __future__ import annotations

import cartopy.crs as ccrs
import cmocean.cm as cmocean_cm
import numpy as np
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import Normalize

from romscope.core.index_masking import ce2coast_invalid_domain_mask
from romscope.core.types import GridData
from romscope.plot.basemap_cartopy import setup_map_axes

# Belgian Continental Zone boundary (closed ring), lon/lat.
# Ported verbatim from plotbcz.bcz_bound() -- same constant used in
# romscope.plot.grid_extent.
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

DEFAULT_CLEVS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]


def plot_seasonal_oxygen_consumption(
    grid: GridData,
    field: np.ndarray,
    season: str,
    *,
    lon_min: float = -3.3,
    lon_max: float = 10.2,
    lat_min: float = 50.5,
    lat_max: float = 59.3,
    clevs: list[float] = DEFAULT_CLEVS,
    exclude_invalid_domain: bool = True,
    show_season_label: bool = True,
    coastline_resolution: str = "50m",
):
    """Plot one season's oxygen consumption map.

    Parameters
    ----------
    grid:
        Output of ``load_grid``.
    field:
        2D oxygen consumption field for this season (mmol O2 m-2 d-1),
        output of ``load_seasonal_oxygen_consumption``.
    season:
        Season name, used for the in-panel label if
        ``show_season_label`` is True.
    lon_min, lon_max, lat_min, lat_max:
        Map extent. Defaults match the original script's domain.
    clevs:
        Filled-contour colour scale boundaries.
    exclude_invalid_domain:
        If True, mask out the known invalid-domain patch (see
        ``romscope.core.index_masking`` -- a region outside the valid
        model domain for this specific CE2COAST grid). Set False for
        a different grid where this exclusion doesn't apply.
    show_season_label:
        If True, draw a boxed text label with the season name in the
        lower-right of the panel (matches the original figure's
        in-panel "Winter"/"Spring"/etc. labels).
    coastline_resolution:
        Natural Earth scale for coastlines/borders.

    Returns
    -------
    (fig, ax)
    """
    cmap = cmocean_cm.solar_r
    norm = Normalize(vmin=clevs[0], vmax=clevs[-1])

    fig, ax, cax, _ = setup_map_axes(
        lon_min, lon_max, lat_min, lat_max,
        coastline_resolution=coastline_resolution,
        colorbar_orientation="vertical",
        figsize=(8, 9),
    )
    ColorbarBase(cax, cmap=cmap, boundaries=clevs, orientation="vertical", norm=norm)

    data_crs = ccrs.PlateCarree()

    var = np.array(field, dtype=float, copy=True)
    var[var > clevs[-1]] = clevs[-1]
    var[var < 0] = 0.01
    if grid.mask is not None:
        var[grid.mask == 0] = np.nan

    if exclude_invalid_domain:
        invalid = ce2coast_invalid_domain_mask(var.shape)
        var[invalid] = np.nan

    ax.contourf(grid.lon, grid.lat, var, levels=clevs, cmap=cmap, norm=norm, transform=data_crs)

    ax.plot(BCZ_BOUNDARY_LON, BCZ_BOUNDARY_LAT, color="black", linewidth=1.0, transform=data_crs)

    if show_season_label:
        ax.text(
            0.97, 0.03, season, transform=ax.transAxes,
            fontsize=14, ha="right", va="bottom",
            bbox=dict(facecolor="white", edgecolor="black", boxstyle="square,pad=0.4"),
        )

    return fig, ax
