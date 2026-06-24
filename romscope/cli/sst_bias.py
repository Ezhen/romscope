"""
Command-line entry point for romscope seasonal SST bias maps
(model vs satellite).

Example
-------
    python -m romscope.cli.sst_bias \\
        --roms-template "/path/.../Hindcast_CE2COAST_AVG_{year}_2c_era5_bcorr.nc" \\
        --satellite-template "/path/.../DMI_BAL_SST_L4_REP_OBSERVATIONS_{year}_sst.nc" \\
        --years 1993 1994 1995 \\
        --layout combined --output SST_bias.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

from romscope.io.sst_bias import SEASON_ORDER, compute_seasonal_sst_bias, load_grid_from_avg_file
from romscope.plot.sst_bias import plot_seasonal_sst_bias_panel, plot_seasonal_sst_bias_row


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot seasonal model-vs-satellite SST bias maps."
    )
    parser.add_argument("--roms-template", required=True,
                         help="Format string with a {year} placeholder for the ROMS AVG NetCDF path")
    parser.add_argument("--satellite-template", required=True,
                         help="Format string with a {year} placeholder for the satellite SST NetCDF path")
    parser.add_argument("--years", type=int, nargs="+", required=True,
                         help="Simulation years to include")
    parser.add_argument("--layout", choices=["separate", "combined"], default="combined",
                         help="'separate' saves one PNG per season; 'combined' assembles all 4 "
                              "into one row with a shared colorbar, labeled A/B/C/D (matches the "
                              "source PDF -- default: %(default)s)")
    parser.add_argument("--output-dir", type=Path, default=Path("."),
                         help="Output directory (default: current directory)")
    parser.add_argument("--output", type=Path, default=Path("SST_bias_combined.png"),
                         help="Output filename for --layout combined (default: %(default)s)")
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    grid = load_grid_from_avg_file(args.roms_template.format(year=args.years[0]))
    result = compute_seasonal_sst_bias(
        years=args.years,
        path_template_roms=args.roms_template,
        path_template_satellite=args.satellite_template,
        grid=grid,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.layout == "separate":
        for season in SEASON_ORDER:
            fig, _ = plot_seasonal_sst_bias_panel(grid, result.bias[season], season)
            out = args.output_dir / f"Hindcast_SST_bias_{season}.png"
            fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
            print(f"Saved {out}")
    else:
        fig, _ = plot_seasonal_sst_bias_row(grid, result.bias)
        out = args.output_dir / args.output
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        print(f"Saved {out}")

    for season in SEASON_ORDER:
        print(f"{season}: {result.n_months_per_season[season]} (year, month) pairs contributed")


if __name__ == "__main__":
    main()
