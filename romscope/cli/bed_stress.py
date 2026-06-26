"""
Command-line entry point for romscope seasonal bed stress maps.

Example
-------
    python -m romscope.cli.bed_stress \\
        --history-file Hindcast_CE2COAST_HIS_2023_2c_atm3_daily.nc \\
        --restart-file Hindcast_CE2COAST_RST_2023_2c_atm3.nc \\
        --output-dir ./figures --statistic both
"""

from __future__ import annotations

import argparse
from pathlib import Path

from romscope.core.bed_stress import SEASON_ORDER
from romscope.io.bed_stress import (
    load_critical_erosion_stress,
    load_grid,
    load_seasonal_bed_stress,
)
from romscope.plot.bed_stress import DEFAULT_BOUNDS_MAX, plot_bed_stress


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot seasonal bed stress mean and/or std maps."
    )
    parser.add_argument("--history-file", type=Path, required=True,
                         help="ROMS history NetCDF (daily or finer) with bustr/bvstr/ocean_time")
    parser.add_argument("--restart-file", type=Path, default=None,
                         help="ROMS restart NetCDF with mudmass_01/sandmass_01, for computing "
                              "critical erosion stress (optional -- only used with --print-critical-stress)")
    parser.add_argument("--statistic", choices=["mean", "std", "both"], default="both",
                         help="Which statistic(s) to plot (default: %(default)s)")
    parser.add_argument("--bounds-max", type=float, default=DEFAULT_BOUNDS_MAX,
                         help="Colour scale max, Pa (default: %(default)s, matching the live "
                              "script -- pass 1.0 to match the source PDF's wider scale instead)")
    parser.add_argument("--print-critical-stress", action="store_true",
                         help="Compute and print mean critical erosion stress (requires --restart-file)")
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    grid = load_grid(args.history_file)
    result = load_seasonal_bed_stress(args.history_file)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    statistics = ["mean", "std"] if args.statistic == "both" else [args.statistic]
    for stat in statistics:
        field_by_season = getattr(result, stat)
        for season in SEASON_ORDER:
            fig, _ = plot_bed_stress(grid, field_by_season[season], bounds_max=args.bounds_max)
            out = args.output_dir / f"Stress_{stat}_{season}.png"
            fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
            print(f"Saved {out}")

    if args.print_critical_stress:
        if args.restart_file is None:
            parser.error("--print-critical-stress requires --restart-file")
        import numpy as np
        crit = load_critical_erosion_stress(args.restart_file)
        print(f"Mean critical erosion stress: {np.nanmean(crit):.4f} Pa")


if __name__ == "__main__":
    main()
