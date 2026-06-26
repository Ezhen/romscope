"""
Command-line entry point for romscope CMEMS vs ROMS chlorophyll
comparison maps.

Example
-------
    python -m romscope.cli.chlorophyll \\
        --cmems-file cmems_chl_sat_2006.nc \\
        --roms-file Hindcast_CE2COAST_AVG_2006_2c_mar.nc \\
        --output-dir ./figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

from romscope.io.chlorophyll import (
    SEASON_ORDER,
    load_cmems_seasonal_chlorophyll,
    load_roms_grid,
    load_roms_seasonal_chlorophyll,
)
from romscope.plot.chlorophyll import plot_chlorophyll_comparison


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot seasonal CMEMS vs ROMS-derived chlorophyll comparison maps."
    )
    parser.add_argument("--cmems-file", type=Path, required=True,
                         help="CMEMS chlorophyll NetCDF with monthly CHL")
    parser.add_argument("--roms-file", type=Path, required=True,
                         help="ROMS AVG NetCDF with phytoplankton, NO3, lat_rho, mask_rho")
    parser.add_argument("--no-sanity-cap", action="store_true",
                         help="Disable the >40 sanity cap fix, reproducing the original "
                              "script's actual (uncapped, due to a ==/= typo) behaviour exactly")
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--run-tag", default="run",
                         help="Tag included in output filenames (default: %(default)s)")
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    cmems_lon, cmems_lat, cmems_chl_by_season = load_cmems_seasonal_chlorophyll(args.cmems_file)
    roms_chl_by_season = load_roms_seasonal_chlorophyll(
        args.roms_file, sanity_cap=None if args.no_sanity_cap else 40.0,
    )
    grid = load_roms_grid(args.roms_file)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for season in SEASON_ORDER:
        fig, _ = plot_chlorophyll_comparison(
            cmems_lon, cmems_lat, cmems_chl_by_season[season],
            grid.lon, grid.lat, roms_chl_by_season[season], grid.mask,
        )
        out = args.output_dir / f"Full_map_CHL_{args.run_tag}_{season}.png"
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
