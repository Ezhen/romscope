"""
Mud fraction and sediment bed-type classification maps.

Refactored from the original `Plot_mud_content.py` (Basemap, two
plot variants toggled by hardcoded booleans). Both variants are now
separate functions you call explicitly; nothing is toggled by editing
module-level flags.

A third figure variant exists in the wild (Mud_content_with_stations.pdf
-- continuous colorbar 0-1024 with non-linear-looking bounds, full
station-name labels) that does not match either `plot_mud_content` or
`plot_bed_type` as found in the source script. It's not reproduced
here -- see the TODO at the bottom of this module.
"""

from __future__ import annotations

import cartopy.crs as ccrs
import cmocean.cm as cmocean_cm
import matplotlib as mpl
import numpy as np

from romscope.core.types import GridData, FieldData, StationSet
from romscope.plot.basemap_cartopy import setup_map_axes

# Mud fraction (%) is classed into three perennial bed states, following
# the convention used in early ROMS sediment-process modifications:
#   < MUD_NONCOHESIVE_MAX_PCT        -> noncohesive
#   MUD_NONCOHESIVE_MAX_PCT to
#     MUD_COHESIVE_MIN_PCT           -> transitional
#   >= MUD_COHESIVE_MIN_PCT          -> cohesive
# The exact percentage within a class (e.g. 60% vs 70%) doesn't matter
# for this classification -- only which side of these two thresholds it
# falls on.
MUD_NONCOHESIVE_MAX_PCT = 10.0
MUD_COHESIVE_MIN_PCT = 30.0

BED_TYPE_NONCOHESIVE = 0.5
BED_TYPE_TRANSITIONAL = 1.5
BED_TYPE_COHESIVE = 2.5
BED_TYPE_BOUNDARIES = [0, 1, 2, 3]
BED_TYPE_LABELS = {
    BED_TYPE_NONCOHESIVE: "noncohesive (<10%)",
    BED_TYPE_TRANSITIONAL: "transitional (10-30%)",
    BED_TYPE_COHESIVE: "cohesive (>=30%)",
}


def classify_bed_type(mud_pct: np.ndarray) -> np.ndarray:
    """Classify mud fraction (%) into noncohesive/transitional/cohesive.

    This replaces the original script's sequential overwrite
    (`av[av<10]=0.5; av[av>30]=2.5; av[av>2.5]=1.5`), which mutated the
    array in place across three dependent steps and put exactly 30.0%
    in the wrong bin (caught by the strict `>` in step 2, then swept
    into "transitional" by step 3's `>2.5`). This version classifies
    the *original* values directly, with explicit boundaries, so the
    behaviour doesn't depend on the order statements happen to run in.

    NaNs (e.g. masked land) pass through as NaN.
    """
    out = np.select(
        [
            mud_pct < MUD_NONCOHESIVE_MAX_PCT,
            mud_pct >= MUD_COHESIVE_MIN_PCT,
        ],
        [BED_TYPE_NONCOHESIVE, BED_TYPE_COHESIVE],
        default=BED_TYPE_TRANSITIONAL,
    )
    return np.where(np.isnan(mud_pct), np.nan, out)


def plot_mud_content(
    grid: GridData,
    mud_field: FieldData,
    stations: StationSet | None = None,
    lon_min: float = -4.0,
    lon_max: float = 10.5,
    lat_min: float = 50.5,
    lat_max: float = 59.6,
    bounds: list[float] | None = None,
    label_offset_m: tuple[float, float] = (18000, 18000),
):
    """Plot continuous mud fraction (%) over the model grid, with
    optional station markers.

    Parameters
    ----------
    grid:
        Output of romscope.io.roms.load_grid.
    mud_field:
        Output of romscope.io.roms.load_mud_fraction (values in %).
    stations:
        Optional station markers (output of romscope.core.load_stations).
    bounds:
        Colour scale boundaries. Defaults to 2%-wide bins from 0-100%
        (matches the original script's `np.arange(0, 102, 2)`).
    label_offset_m:
        (dx, dy) in projected map metres for station name labels.

    Returns
    -------
    (fig, ax)
    """
    if bounds is None:
        bounds = list(np.arange(0, 102, 2))

    cmap = cmocean_cm.turbid
    norm = mpl.colors.BoundaryNorm(bounds, cmap.N)

    fig, ax, cax, _ = setup_map_axes(
        lon_min, lon_max, lat_min, lat_max,
        colorbar_orientation="vertical", figsize=(12, 8), draw_rivers=False,
    )
    mpl.colorbar.ColorbarBase(cax, cmap=cmap, boundaries=bounds, norm=norm, orientation="vertical")

    data_crs = ccrs.PlateCarree()
    values = np.clip(mud_field.values, bounds[0] + 0.01, bounds[-1] - 0.01)
    ax.contourf(grid.lon, grid.lat, values, levels=bounds, cmap=cmap, norm=norm, transform=data_crs)

    if stations is not None:
        _annotate_stations(ax, stations, marker="*", color="m", size=150, label_offset_m=label_offset_m)

    return fig, ax


def plot_bed_type(
    grid: GridData,
    mud_field: FieldData,
    bathymetry: FieldData | None = None,
    stations: StationSet | None = None,
    lon_min: float = -4.0,
    lon_max: float = 10.0,
    lat_min: float = 51.0,
    lat_max: float = 59.2,
    depth_contours_m: list[float] = (50, 100, 150),
    label_offset_m: tuple[float, float] = (18000, 18000),
):
    """Plot the 3-class sediment bed-type map (noncohesive/transitional/
    cohesive), optionally with bathymetric contour lines and station
    markers.

    Parameters
    ----------
    grid:
        Output of romscope.io.roms.load_grid.
    mud_field:
        Output of romscope.io.roms.load_mud_fraction (values in %).
    bathymetry:
        Optional output of romscope.io.roms.load_bathymetry, used to
        draw depth contour lines (e.g. 50/100/150 m) on top.
    stations:
        Optional station markers.
    depth_contours_m:
        Depth contour levels to draw if bathymetry is given. Note
        these are in the same sign convention as `bathymetry.values`
        (negative below sea level) -- the original script's
        `levels=[50,100,150]` only worked because it contoured the raw
        positive-down 'h' variable directly; passing positive numbers
        here against romscope's negative-down convention would draw
        nothing. This function negates for you internally.
    label_offset_m:
        (dx, dy) in projected map metres for station name labels.

    Returns
    -------
    (fig, ax)
    """
    cmap = mpl.cm.inferno_r
    norm = mpl.colors.BoundaryNorm(BED_TYPE_BOUNDARIES, cmap.N)

    fig, ax, cax, _ = setup_map_axes(
        lon_min, lon_max, lat_min, lat_max,
        colorbar_orientation="vertical", figsize=(12, 8), draw_rivers=False,
    )
    mpl.colorbar.ColorbarBase(
        cax, cmap=cmap, boundaries=BED_TYPE_BOUNDARIES, norm=norm, orientation="vertical",
    )

    data_crs = ccrs.PlateCarree()
    bed_class = classify_bed_type(mud_field.values)
    ax.contourf(
        grid.lon, grid.lat, bed_class,
        levels=BED_TYPE_BOUNDARIES, cmap=cmap, norm=norm, transform=data_crs,
    )

    if bathymetry is not None:
        # romscope bathymetry is negative below sea level; the requested
        # contour levels are given as positive depths, so negate -- and
        # sort, since matplotlib requires strictly increasing levels and
        # negating a [50, 100, 150]-style increasing list produces a
        # decreasing one.
        levels = sorted(-d for d in depth_contours_m)
        ax.contour(
            grid.lon, grid.lat, bathymetry.values,
            levels=levels, colors="blue", transform=data_crs,
        )

    if stations is not None:
        _annotate_stations(
            ax, stations, marker="o", color="c", size=150,
            label_offset_m=label_offset_m, label_bgcolor="w",
        )

    return fig, ax


def _annotate_stations(ax, stations, *, marker, color, size, label_offset_m, label_bgcolor=None):
    """Shared station-scatter-plus-label helper for both plot functions."""
    data_crs = ccrs.PlateCarree()
    ax.scatter(stations.lon, stations.lat, marker=marker, c=color, s=size, transform=data_crs)

    proj_coords = ax.projection.transform_points(data_crs, stations.lon, stations.lat)
    dx, dy = label_offset_m
    annotate_kwargs = dict(fontsize=12, xycoords="data")
    if label_bgcolor is not None:
        annotate_kwargs["backgroundcolor"] = label_bgcolor
    for i, name in enumerate(stations.names):
        x_proj, y_proj = proj_coords[i, 0], proj_coords[i, 1]
        ax.annotate(name, xy=(x_proj + dx, y_proj + dy), **annotate_kwargs)


# TODO: A third figure variant (Mud_content_with_stations.pdf) shows a
# continuous colorbar spanning 0-1024 with bounds that look log-ish
# (16/64/124/256/512/1024) and full station-name point labels in a
# different style than either function above. This doesn't match
# `mud_content` (0-100%, 2%-wide bins) or `type_bed` (3-class, 0-3) as
# they exist in the source script. Likely either:
#   (a) a different variable entirely (grain size? SPM concentration in
#       g/m3, which would plausibly span this range?), or
#   (b) an older/parallel version of this script not included here.
# Confirm which, and which NetCDF variable it reads, before adding a
# third plot function -- don't want to guess the field and get the
# physics wrong.
