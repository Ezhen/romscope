"""
Command-line entry point for romscope grid_extent (bathymetry + rivers
+ coastal stations map).

Example
-------
    python -m romscope.cli.grid_extent \\
        --grid-file /path/to/NS_TEST_1_Jerlov2.nc \\
        --river-file /path/to/Rivers_BGS_UNIFIED_2068.nc \\
        --output Map_Rivers_and_Bathymetry.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

from romscope.core.stations import load_stations
from romscope.plot.grid_extent import (
    DEFAULT_COASTAL_STATIONS_CSV,
    DEFAULT_RIVER_MOUTHS_CSV,
    load_grid_with_depth,
    load_river_mouths,
    plot_bathymetry_rivers_stations,
    resolve_river_mouth_coords,
)

# Defaults reflect Eugene's CE2COAST_BGC speed-up run; override via CLI
# for any other grid/river-forcing pair.
_DEFAULT_GRID_FILE = (
    "/CECI/home/ulg/mast/eivanov/COAWST37_BGC/Projects/CE2COAST_BGC/"
    "Speed_up/NS_TEST_1_Jerlov2.nc"
)
_DEFAULT_RIVER_FILE = (
    "/CECI/home/ulg/mast/eivanov/COAWST37_BGC/Projects/CE2COAST_BGC/"
    "Speed_up/Rivers_BGS_UNIFIED_2068.nc"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot North Sea grid bathymetry with river-mouth and coastal "
            "station markers."
        )
    )
    parser.add_argument(
        "--grid-file", type=Path, default=Path(_DEFAULT_GRID_FILE),
        help="ROMS grid/history NetCDF with lon_rho/lat_rho/mask_rho/h "
             f"(default: {_DEFAULT_GRID_FILE})",
    )
    parser.add_argument(
        "--river-file", type=Path, default=Path(_DEFAULT_RIVER_FILE),
        help="ROMS river-forcing NetCDF with river_Xposition/"
             f"river_Eposition/river_transport (default: {_DEFAULT_RIVER_FILE})",
    )
    parser.add_argument(
        "--river-metadata-csv", type=Path, default=DEFAULT_RIVER_MOUTHS_CSV,
        help="CSV of river names + label offsets, row-order-matched to "
             "--river-file's river dimension (default: bundled North Sea set)",
    )
    parser.add_argument(
        "--stations-csv", type=Path, default=DEFAULT_COASTAL_STATIONS_CSV,
        help="CSV of coastal station name/group/lon/lat "
             "(default: bundled North Sea set)",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("Map_Rivers_and_Bathymetry.png"),
        help="Output image path (default: %(default)s)",
    )
    parser.add_argument(
        "--annotate-river-names", action="store_true",
        help="Draw river name + mean transport labels (off by default, "
             "as in the original script).",
    )
    parser.add_argument(
        "--dpi", type=int, default=300, help="Output DPI (default: %(default)s)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    grid, depth_m = load_grid_with_depth(args.grid_file)
    rivers = load_river_mouths(args.river_file, metadata_csv=args.river_metadata_csv)
    rivers = resolve_river_mouth_coords(rivers, grid)
    stations = load_stations(args.stations_csv)

    fig, _ = plot_bathymetry_rivers_stations(
        grid, depth_m, rivers, stations,
        annotate_river_names=args.annotate_river_names,
    )
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
