"""
Months-of-stratification climatology map, with a salinity
stratification boundary overlay.

Reproduces panel A from the source PDF
(`Stratification_numlber_of_months.py`).
"""

from __future__ import annotations

import cartopy.crs as ccrs
import numpy as np
from matplotlib import cm
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import BoundaryNorm

from romscope.core.stratification_climatology import N_SAMPLES
from romscope.core.types import GridData
from romscope.plot.basemap_cartopy import setup_map_axes


def plot_stratification_climatology(
    grid: GridData,
    months_count: np.ndarray,
    salinity_boundary: np.ndarray | None = None,
    *,
    lon_min: float = -4.0,
    lon_max: float = 10.0,
    lat_min: float = 50.8,
    lat_max: float = 59.3,
    coastline_resolution: str = "50m",
    figsize: tuple[float, float] = (10, 10),
):
    """Plot the months-of-stratification count map, with an optional
    dashed salinity-stratification boundary contour overlaid.

    Parameters
    ----------
    grid:
        Output of ``romscope.io.stratification_climatology.load_grid_with_depth``.
    months_count:
        2D field, 0 to N_SAMPLES (4), output of
        ``compute_stratification_climatology``.
    salinity_boundary:
        Optional 2D 0/1 field marking the salinity stratification
        boundary -- drawn as a dashed contour line if given (matches
        the original's ``m1.contour(..., salt, levels=1, ...,
        linestyles='dashed')``).
    coastline_resolution:
        Natural Earth scale for coastlines.

    Returns
    -------
    (fig, ax)
    """
    cmap = cm.Paired
    bounds = list(np.arange(N_SAMPLES + 1))
    norm = BoundaryNorm(bounds, cmap.N)

    fig, ax, cax, _ = setup_map_axes(
        lon_min, lon_max, lat_min, lat_max,
        coastline_resolution=coastline_resolution,
        colorbar_orientation="vertical",
        figsize=figsize,
    )
    ColorbarBase(cax, cmap=cmap, norm=norm, boundaries=bounds, orientation="vertical", alpha=0.75)

    data_crs = ccrs.PlateCarree()

    ax.contourf(
        grid.lon, grid.lat, months_count, levels=bounds, norm=norm, cmap=cmap,
        alpha=0.75, transform=data_crs, transform_first=True,
    )

    if salinity_boundary is not None:
        ax.contour(
            grid.lon, grid.lat, salinity_boundary, levels=[1], cmap="twilight",
            linewidths=3, linestyles="dashed", transform=data_crs,
        )

    return fig, ax
