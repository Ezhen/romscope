"""
Command-line entry point for romscope seasonal oxic remineralization
(oxygen consumption) spatial maps.

Produces four separate PNGs, one per season -- matching how the
original figure was assembled (Python makes the individual panels,
the 2x2 grid + shared colorbar layout was done in PowerPoint).

Example
-------
    python -m romscope.cli.oxic_remineralization \\
        --grid-file /path/to/grid.nc \\
        --history-file /path/to/Hindcast_CE2COAST_HIS_2023_2c_atm3.nc \\
        --output-dir ./figures --run-tag atm3
"""

from __future__ import annotations

import argparse
from pathlib import Path

from romscope.io.oxic_remineralization import (
    SEASON_ORDER,
    load_grid,
    load_seasonal_oxygen_consumption,
)
from romscope.plot.oxic_remineralization import plot_seasonal_oxygen_consumption


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot seasonal oxygen consumption (oxic remineralization) maps, one PNG per season."
    )
    parser.add_argument("--grid-file", type=Path, required=True,
                         help="ROMS grid/history NetCDF with lon_rho/lat_rho/mask_rho")
    parser.add_argument("--history-file", type=Path, required=True,
                         help="ROMS history NetCDF with monthly boxcon_03 (12 entries, Jan-Dec)")
    parser.add_argument("--n-depth-layers", type=int, default=23,
                         help="Number of near-surface bed layers to sum over (default: %(default)s)")
    parser.add_argument("--run-tag", default="run",
                         help="Tag included in output filenames (default: %(default)s)")
    parser.add_argument("--unit-tag", default="mol",
                         help="Unit tag included in output filenames, for parity with the "
                              "original script's filename convention (default: %(default)s)")
    parser.add_argument("--no-invalid-domain-exclusion", action="store_true",
                         help="Don't apply the CE2COAST-specific invalid-domain exclusion patch "
                              "(use this for any grid other than the original CE2COAST_2006 grid)")
    parser.add_argument("--no-season-label", action="store_true",
                         help="Don't draw the in-panel season name label (e.g. if you're adding "
                              "labels yourself in PowerPoint)")
    parser.add_argument("--output-dir", type=Path, default=Path("."),
                         help="Directory for output PNGs (default: current directory)")
    parser.add_argument("--dpi", type=int, default=500,
                         help="Output DPI (default: %(default)s, matching the original script)")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    grid = load_grid(args.grid_file)
    seasonal = load_seasonal_oxygen_consumption(args.history_file, n_depth_layers=args.n_depth_layers)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for p, season in enumerate(SEASON_ORDER):
        fig, _ = plot_seasonal_oxygen_consumption(
            grid, seasonal[season], season,
            exclude_invalid_domain=not args.no_invalid_domain_exclusion,
            show_season_label=not args.no_season_label,
        )
        out = args.output_dir / f"Oxic_remineralization_spatial_{args.run_tag}_{args.unit_tag}_{p}_{season}.png"
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
