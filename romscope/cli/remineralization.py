"""
Command-line entry point for romscope carbon remineralization
model-vs-observation comparison plots.

Example
-------
    python -m romscope.cli.remineralization \\
        --grid-file /path/to/grid.nc \\
        --history-file 2020:/path/to/Hindcast_CE2COAST_HIS_2020_2c_atm3.nc \\
        --history-file 2021:/path/to/Hindcast_CE2COAST_HIS_2021_2c_atm3.nc \\
        --time-index 4 --n-depth-layers 25 \\
        --output-dir ./figures --run-tag atm3
"""

from __future__ import annotations

import argparse
from pathlib import Path

from romscope.io.roms import load_grid
from romscope.plot.remineralization import (
    DEFAULT_OBSERVATIONS_CSV,
    compare_remineralization_at_stations,
    load_station_observations,
    plot_remineralization_comparison,
)


def _parse_history_file_arg(value: str) -> tuple[int, str]:
    """Parse a 'YEAR:path' argument into (year, path)."""
    year_str, _, path = value.partition(":")
    if not path:
        raise argparse.ArgumentTypeError(
            f"--history-file expects 'YEAR:path', got {value!r}"
        )
    return int(year_str), path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare ROMS sediment carbon remineralization against field observations."
    )
    parser.add_argument("--grid-file", type=Path, required=True,
                         help="ROMS grid/history NetCDF with lon_rho/lat_rho/mask_rho")
    parser.add_argument(
        "--history-file", action="append", required=True, dest="history_files",
        type=_parse_history_file_arg, metavar="YEAR:PATH",
        help="ROMS history NetCDF for one simulation year, as YEAR:PATH. "
             "Repeat for multiple years -- they are averaged.",
    )
    parser.add_argument("--time-index", type=int, required=True,
                         help="Time index into the history file (e.g. month-of-year index)")
    parser.add_argument("--n-depth-layers", type=int, required=True,
                         help="Number of near-surface bed layers to sum over")
    parser.add_argument("--observations-csv", type=Path, default=DEFAULT_OBSERVATIONS_CSV,
                         help="CSV of field station observations (default: bundled De Borger 2021 set)")
    parser.add_argument("--exclude-station", action="append", default=[], dest="excluded_stations",
                         help="Station name(s) to exclude (e.g. stations outside the grid domain). "
                              "Repeat for multiple. Default excludes none -- pass --exclude-station F770 "
                              "to match the original script's behaviour.")
    parser.add_argument("--run-tag", default="run",
                         help="Tag included in output filenames (default: %(default)s)")
    parser.add_argument("--output-dir", type=Path, default=Path("."),
                         help="Directory for output PNGs (default: current directory)")
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    grid = load_grid(args.grid_file)
    obs = load_station_observations(args.observations_csv, exclude=args.excluded_stations)

    history_files_by_year = dict(args.history_files)

    comparison = compare_remineralization_at_stations(
        grid, obs.names, obs.lon, obs.lat, obs.observed,
        history_files_by_year=history_files_by_year,
        time_index=args.time_index, n_depth_layers=args.n_depth_layers,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig, _ = plot_remineralization_comparison(comparison, as_percent=False)
    out = args.output_dir / f"Carbon_remineralization_{args.run_tag}_{args.n_depth_layers}.png"
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved {out}")

    fig, _ = plot_remineralization_comparison(comparison, as_percent=True)
    out = args.output_dir / f"Carbon_remineralization_percent_{args.run_tag}_{args.n_depth_layers}.png"
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
