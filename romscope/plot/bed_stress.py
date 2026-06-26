"""
Seasonal bed stress (mean or std) maps.

Reproduces the per-season panels from `Bed_stress.py`.
"""

from __future__ import annotations

import cartopy.crs as ccrs
import cmocean.cm as cmocean_cm
import numpy as np
from matplotlib.colorbar import ColorbarBase

from romscope.core.types import GridData
from romscope.plot.basemap_cartopy import setup_map_axes

# Matches the original script's final, active bounds (0 to 0.5 by
# 0.05) -- the source PDF appears to be from a different run/version
# with bounds 0-1.0; per Eugene, treat this as the same divergence
# pattern seen in other modules (script and figure not aligned) and
# proceed with what the live script actually computes. Bounds are
# fully configurable; override bounds_max if your run needs the wider
# range to match the PDF.
DEFAULT_BOUNDS_MAX = 0.5
DEFAULT_BOUNDS_STEP = 0.05


def plot_bed_stress(
    grid: GridData,
    field: np.ndarray,
    label: str | None = None,
    *,
    lon_min: float = -4.0,
    lon_max: float = 10.8,
    lat_min: float = 48.0,
    lat_max: float = 59.6,
    bounds_max: float = DEFAULT_BOUNDS_MAX,
    bounds_step: float = DEFAULT_BOUNDS_STEP,
    coastline_resolution: str = "50m",
    figsize: tuple[float, float] = (12, 8),
):
    """Plot one bed-stress field (mean or std, already seasonally
    aggregated) as a filled contour map.

    Parameters
    ----------
    grid:
        Output of ``romscope.io.bed_stress.load_grid`` (full,
        un-trimmed shape -- this function trims lon/lat to match the
        destaggered field internally).
    field:
        2D bed stress field (mean or std), on the destaggered
        (eta_rho-1, xi_rho-1) grid -- i.e. one entry from
        ``SeasonalBedStress.mean``/``.std``.
    label:
        Optional in-panel label (e.g. 'A'/'B'/'C'/'D' to match a
        specific figure's panel labelling, or the season name).
    bounds_max, bounds_step:
        Colour scale max and step (default 0-0.5 by 0.05, matching
        the original script's live bounds -- NOT the 0-1.0 seen in
        the source PDF, which is from an unaligned run/version; pass
        bounds_max=1.0 to match that figure's scale instead).
    coastline_resolution:
        Natural Earth scale for coastlines.

    Returns
    -------
    (fig, ax)
    """
    cmap = cmocean_cm.balance
    bounds = list(np.arange(0.0, bounds_max + bounds_step, bounds_step))

    fig, ax, cax, _ = setup_map_axes(
        lon_min, lon_max, lat_min, lat_max,
        coastline_resolution=coastline_resolution,
        colorbar_orientation="vertical",
        figsize=figsize,
    )
    ColorbarBase(cax, cmap=cmap, boundaries=bounds, orientation="vertical")

    data_crs = ccrs.PlateCarree()

    # grid.lon/lat are full (un-trimmed) shape; field is on the
    # destaggered (eta_rho-1, xi_rho-1) grid -- trim to match.
    lon_trimmed = grid.lon[:-1, :-1]
    lat_trimmed = grid.lat[:-1, :-1]

    var = np.array(field, dtype=float, copy=True)
    var[var > bounds[-1]] = bounds[-1] - 0.01
    var[var < bounds[0]] = bounds[0] + 0.01

    ax.contourf(
        lon_trimmed, lat_trimmed, var, levels=bounds, cmap=cmap,
        transform=data_crs, transform_first=True,
    )

    if label:
        ax.text(
            0.95, 0.05, label, transform=ax.transAxes,
            fontsize=14, ha="right", va="bottom",
        )

    return fig, ax
