"""
Bathymetry + river-mouth + coastal-station map for the North Sea grid.

Replaces the original Basemap-based ``plotbcz.grid_instance`` /
``plotbcz.bcz_bound`` with cartopy equivalents (now shared via
``basemap_cartopy.setup_map_axes``), and externalises the hardcoded
river-label-shift and coastal-station lists to CSV files under
``romscope/data/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cartopy.crs as ccrs
import cmocean.cm as cmocean_cm
import numpy as np
import pandas as pd
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import BoundaryNorm
from netCDF4 import Dataset

from romscope.core.types import GridData, StationSet
from romscope.plot.basemap_cartopy import setup_map_axes

DATA_DIR = Path(__file__).parent.parent / "data"
DEFAULT_RIVER_MOUTHS_CSV = DATA_DIR / "river_mouths_north_sea.csv"
DEFAULT_COASTAL_STATIONS_CSV = DATA_DIR / "coastal_stations_north_sea.csv"

# Belgian Continental Zone boundary (closed ring), lon/lat.
# Ported verbatim from plotbcz.bcz_bound().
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

DEPTH_CONTOUR_LEVELS_M = [-200, -175, -150, -125, -100, -75, -50, -40, -30, -20, -10, 0]
DEPTH_FLOOR_M = -200  # depths shallower (more negative) than this are clipped


@dataclass
class RiverMouths:
    """River mouth locations, transports, and label offsets.

    ``lon``/``lat`` are resolved against a grid's ``lon``/``lat`` using
    the river forcing file's ``river_Xposition``/``river_Eposition``
    index pairs -- see ``resolve_river_mouth_coords``.
    """

    names: list[str]
    x_index: np.ndarray
    e_index: np.ndarray
    mean_transport_m3s: np.ndarray
    label_dx: np.ndarray
    label_dy: np.ndarray
    lon: np.ndarray | None = None
    lat: np.ndarray | None = None


def load_grid_with_depth(grid_file: str | Path) -> tuple[GridData, np.ndarray]:
    """Load lon/lat/mask plus this module's own depth-floor-clipped
    bathymetry (kept local since grid_extent's clipping/plotting needs
    differ slightly from io.roms.load_bathymetry's general-purpose
    version).

    Returns
    -------
    (GridData, depth_m) -- depth_m is 2D metres, negative below sea
    level, land NaN, floored at DEPTH_FLOOR_M.
    """
    with Dataset(grid_file, "r") as nc:
        lon = np.asarray(nc.variables["lon_rho"][:])
        lat = np.asarray(nc.variables["lat_rho"][:])
        mask = np.asarray(nc.variables["mask_rho"][:])
        depth_m = -1.0 * np.asarray(nc.variables["h"][:])

    depth_m = np.where(depth_m < DEPTH_FLOOR_M, DEPTH_FLOOR_M, depth_m)
    depth_m = np.where(mask == 0, np.nan, depth_m)
    return GridData(lon=lon, lat=lat, mask=mask), depth_m


def load_river_mouths(
    river_file: str | Path,
    metadata_csv: str | Path = DEFAULT_RIVER_MOUTHS_CSV,
) -> RiverMouths:
    """Load river mouth grid indices and transport from a river-forcing
    NetCDF, joined with static label-offset metadata.

    The NetCDF's river dimension order must match ``metadata_csv`` row
    order exactly. Raises ``ValueError`` on a count mismatch rather
    than silently pairing the wrong rows.

    Parameters
    ----------
    river_file:
        ROMS river-forcing NetCDF containing ``river_Xposition``,
        ``river_Eposition`` and ``river_transport``.
    metadata_csv:
        CSV with columns ``name, label_dx, label_dy``, one row per
        river, in the same order as the NetCDF's river dimension.
    """
    meta = pd.read_csv(metadata_csv, comment="#")

    with Dataset(river_file, "r") as nc:
        x_index = np.asarray(nc.variables["river_Xposition"][:])
        e_index = np.asarray(nc.variables["river_Eposition"][:])
        transport_m3s = np.asarray(nc.variables["river_transport"][:])

    n_nc, n_meta = len(x_index), len(meta)
    if n_nc != n_meta:
        raise ValueError(
            f"River count mismatch: '{river_file}' has {n_nc} rivers but "
            f"'{metadata_csv}' has {n_meta} rows. Rows are matched to the "
            f"NetCDF's river dimension by position -- check both files "
            f"are for the same river set, in the same order."
        )

    mean_transport_m3s = np.abs(np.nanmean(transport_m3s[:-1, :], axis=0))

    return RiverMouths(
        names=meta["name"].tolist(),
        x_index=x_index,
        e_index=e_index,
        mean_transport_m3s=mean_transport_m3s,
        label_dx=meta["label_dx"].to_numpy(dtype=float),
        label_dy=meta["label_dy"].to_numpy(dtype=float),
    )


def resolve_river_mouth_coords(rivers: RiverMouths, grid: GridData) -> RiverMouths:
    """Resolve each river mouth's (x_index, e_index) grid cell to lon/lat
    using the given grid's lon/lat. Returns a new RiverMouths with
    ``lon``/``lat`` populated.
    """
    lon = grid.lon[rivers.e_index.astype(int), rivers.x_index.astype(int)]
    lat = grid.lat[rivers.e_index.astype(int), rivers.x_index.astype(int)]
    return RiverMouths(
        names=rivers.names,
        x_index=rivers.x_index,
        e_index=rivers.e_index,
        mean_transport_m3s=rivers.mean_transport_m3s,
        label_dx=rivers.label_dx,
        label_dy=rivers.label_dy,
        lon=lon,
        lat=lat,
    )


def plot_bathymetry_rivers_stations(
    grid: GridData,
    depth_m: np.ndarray,
    rivers: RiverMouths,
    stations: StationSet,
    lon_min: float = -3.5,
    lon_max: float = 10.5,
    lat_min: float = 48.3,
    lat_max: float = 59.2,
    depth_levels_m: list[float] = DEPTH_CONTOUR_LEVELS_M,
    cmap=None,
    annotate_river_names: bool = False,
    coastline_resolution: str = "50m",
):
    """Plot grid bathymetry with river-mouth and coastal-station markers
    overlaid, plus the BCZ boundary outline.

    Parameters
    ----------
    grid:
        From ``load_grid_with_depth``.
    depth_m:
        From ``load_grid_with_depth``.
    rivers:
        Output of ``resolve_river_mouth_coords`` (must have lon/lat set).
    stations:
        Output of ``romscope.core.stations.load_stations``.
    lon_min, lon_max, lat_min, lat_max:
        Map extent in degrees. Defaults match the original North Sea domain.
    depth_levels_m:
        Filled-contour boundaries for the bathymetry colour scale.
    cmap:
        Matplotlib/cmocean colormap. Defaults to ``cmocean.cm.deep_r``.
    annotate_river_names:
        If True, draw river name + mean transport text labels.
    coastline_resolution:
        Natural Earth scale for coastlines/borders/rivers.

    Returns
    -------
    (fig, ax)
    """
    if rivers.lon is None or rivers.lat is None:
        raise ValueError(
            "rivers.lon/lat are not set -- call resolve_river_mouth_coords("
            "rivers, grid) first."
        )

    if cmap is None:
        cmap = cmocean_cm.deep_r

    fig, ax, cax, _ = setup_map_axes(
        lon_min, lon_max, lat_min, lat_max,
        coastline_resolution=coastline_resolution,
        colorbar_orientation="vertical",
        figsize=(11, 11),
        draw_rivers=True,
    )

    data_crs = ccrs.PlateCarree()
    norm = BoundaryNorm(depth_levels_m, ncolors=cmap.N, clip=True)

    ax.contourf(
        grid.lon, grid.lat, depth_m,
        levels=depth_levels_m, cmap=cmap, norm=norm, alpha=0.8,
        transform=data_crs,
    )
    ColorbarBase(
        cax, cmap=cmap, norm=norm, boundaries=depth_levels_m,
        orientation="vertical", label="m",
    )

    ax.plot(
        BCZ_BOUNDARY_LON, BCZ_BOUNDARY_LAT,
        color="black", linewidth=1.0, transform=data_crs,
    )

    groups = stations.group if stations.group is not None else ["all"] * len(stations.names)
    for g in sorted(set(groups)):
        sel = [gi == g for gi in groups]
        ax.scatter(
            np.asarray(stations.lon)[sel], np.asarray(stations.lat)[sel],
            marker="o", c="r", s=40, transform=data_crs,
        )

    ax.scatter(rivers.lon, rivers.lat, marker="o", c="b", s=100, transform=data_crs)

    if annotate_river_names:
        proj_coords = ax.projection.transform_points(data_crs, rivers.lon, rivers.lat)
        for i, name in enumerate(rivers.names):
            x_proj, y_proj = proj_coords[i, 0], proj_coords[i, 1]
            ax.annotate(
                f"{name}\n{rivers.mean_transport_m3s[i]:.0f} m3/s",
                xy=(x_proj + rivers.label_dx[i], y_proj + rivers.label_dy[i]),
                xycoords="data", fontsize=8, color="m",
                bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.5"),
            )

    return fig, ax
