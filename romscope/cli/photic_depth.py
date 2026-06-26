"""
Command-line entry point for romscope photic depth comparison
(CMEMS satellite vs ROMS model).

Example
-------
    python -m romscope.cli.photic_depth \\
        --cmems-file cmems_mod_nws_bgc_anfc_....nc \\
        --roms-file Hindcast_CE2COAST_DIA_2006_2c_mar_main_test_11.nc \\
        --output-dir ./figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

from romscope.io.photic_depth import SEASON_ORDER, load_photic_depth_comparison
from romscope.plot.photic_depth import plot_photic_depth_comparison


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot seasonal CMEMS vs ROMS photic depth comparison maps."
    )
    parser.add_argument("--cmems-file", type=Path, required=True,
                         help="CMEMS NWS BGC NetCDF with monthly zeu")
    parser.add_argument("--roms-file", type=Path, required=True,
                         help="ROMS DIA NetCDF with Photic")
    parser.add_argument("--time-stride", type=int, default=2,
                         help="ROMS time stride (default: %(default)s, matching the original script)")
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--run-tag", default="run",
                         help="Tag included in output filenames (default: %(default)s)")
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    comparison = load_photic_depth_comparison(args.cmems_file, args.roms_file)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for season in SEASON_ORDER:
        fig, _ = plot_photic_depth_comparison(
            comparison.cmems_lon, comparison.cmems_lat, comparison.cmems_zeu[season],
            comparison.roms_lon, comparison.roms_lat, comparison.roms_photic[season],
        )
        out = args.output_dir / f"Photic_CMEMS_ROMS_{args.run_tag}_{season}.png"
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
