"""
Command-line entry point for romscope residual (time-mean) current maps.

Produces one figure per season (Winter/Spring/Summer/Autumn/Annual),
each a genuine seasonal mean of barotropic ubar/vbar -- unlike the
original script's live code path, which (per Eugene) was an
unfinished exploration into bottom currents and always averaged the
full year regardless of the season label in the output filename.

Example
-------
    python -m romscope.cli.residual_currents \\
        --history-file Hindcast_CE2COAST_AVG_2023_2c_era5_bcorr.nc \\
        --output-dir ./figures --year 2023
"""

from __future__ import annotations

import argparse
from pathlib import Path

from romscope.io.residual_currents import SEASON_ORDER, load_grid, load_residual_currents
from romscope.plot.residual_currents import plot_residual_currents


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot seasonal (and annual) residual barotropic current maps."
    )
    parser.add_argument("--history-file", type=Path, required=True,
                         help="NetCDF with monthly-averaged ubar/vbar (12 entries, Jan-Dec)")
    parser.add_argument("--year", type=int, default=None,
                         help="Year label for output filenames (cosmetic only, default: none)")
    parser.add_argument("--seasons", nargs="+", default=list(SEASON_ORDER),
                         choices=list(SEASON_ORDER),
                         help=f"Which season(s)/Annual to plot (default: all {list(SEASON_ORDER)})")
    parser.add_argument("--speed-max", type=float, default=0.08,
                         help="Colour scale maximum, m/s (default: %(default)s)")
    parser.add_argument("--color-arrows-by-speed", action="store_true",
                         help="Color quiver arrows by local speed instead of solid black "
                              "(a working implementation of speed-proportional arrow styling -- "
                              "see romscope.plot.residual_currents docstring for why the original "
                              "script's attempt at this had no visible effect)")
    parser.add_argument("--no-component-clip", action="store_true",
                         help="Don't clip u/v components at speed_max/2 before plotting "
                              "(the original script's 'Correction' step; default is to apply it)")
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--prefix", default="Residuals",
                         help="Output filename prefix (default: %(default)s)")
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    grid = load_grid(args.history_file)
    result = load_residual_currents(args.history_file, seasons=tuple(args.seasons))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    year_tag = f"_{args.year}" if args.year is not None else ""

    for season in args.seasons:
        fig, _ = plot_residual_currents(
            grid, result.u[season], result.v[season],
            speed_max=args.speed_max,
            clip_component_at_half_max=not args.no_component_clip,
            quiver_color_by_speed=args.color_arrows_by_speed,
        )
        out = args.output_dir / f"{args.prefix}{year_tag}_{season}.png"
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
