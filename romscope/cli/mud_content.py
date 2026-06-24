"""
Command-line entry point for romscope mud-content / bed-type plots.

Example
-------
    python -m romscope.cli.mud_content \\
        --grid-file /path/to/grid.nc \\
        --history-file /path/to/Hindcast_CE2COAST_RST_2003_2c_atm3.nc \\
        --plot mud_content \\
        --output Mud_content.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

from romscope.core.stations import load_stations
from romscope.io.roms import load_bathymetry, load_grid, load_mud_fraction
from romscope.plot.mud_content import plot_bed_type, plot_mud_content

_DEFAULT_STATIONS_CSV = (
    Path(__file__).parent.parent / "data" / "sediment_stations_north_sea.csv"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot mud fraction or sediment bed-type maps from a ROMS sediment history file."
    )
    parser.add_argument("--grid-file", type=Path, required=True,
                         help="ROMS grid/history NetCDF with lon_rho/lat_rho/mask_rho/h")
    parser.add_argument("--history-file", type=Path, required=True,
                         help="ROMS sediment history/restart NetCDF with mudfrac_01")
    parser.add_argument("--plot", choices=["mud_content", "bed_type", "both"], default="both",
                         help="Which plot(s) to produce (default: %(default)s)")
    parser.add_argument("--n-mud-classes", type=int, default=2,
                         help="Number of identical mud sediment classes in the bed config "
                              "(default: %(default)s -- see romscope.io.roms.load_mud_fraction docstring)")
    parser.add_argument("--stations-csv", type=Path, default=_DEFAULT_STATIONS_CSV,
                         help="CSV of station name/lon/lat (default: bundled North Sea transect)")
    parser.add_argument("--no-stations", action="store_true", help="Don't overlay station markers")
    parser.add_argument("--output-dir", type=Path, default=Path("."),
                         help="Directory for output PNGs (default: current directory)")
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    grid = load_grid(args.grid_file)
    mud = load_mud_fraction(args.history_file, n_mud_classes=args.n_mud_classes)
    stations = None if args.no_stations else load_stations(args.stations_csv)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.plot in ("mud_content", "both"):
        fig, _ = plot_mud_content(grid, mud, stations=stations)
        out = args.output_dir / "Mud_content.png"
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        print(f"Saved {out}")

    if args.plot in ("bed_type", "both"):
        bathy = load_bathymetry(args.grid_file)
        fig, _ = plot_bed_type(grid, mud, bathymetry=bathy, stations=stations)
        out = args.output_dir / "Bed_type.png"
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
