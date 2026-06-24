"""
Command-line entry point for the romscope long-term dynamics
shallow-vs-deep seasonal scatter plot.

Example
-------
    python -m romscope.cli.longterm_dynamics \\
        --dia-template "/scratch/.../Hindcast_CE2COAST_DIA_{year}_2c_atm3.nc" \\
        --his-template "/scratch/.../Hindcast_CE2COAST_HIS_{year}_2c_atm3.nc" \\
        --avg-template "/scratch/.../Hindcast_CE2COAST_AVG_{year}_2c_atm3.nc" \\
        --years 2000 2001 2002 2021 2022 2023 \\
        --output PP_temp_seq.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

from romscope.io.longterm_dynamics import DEFAULT_DEPTH_THRESHOLD_M, extract_longterm_dynamics
from romscope.plot.longterm_dynamics import plot_shallow_vs_deep, seasonal_mean_production

# Defaults reflect Eugene's CE2COAST_2006 hindcast run; override via CLI
# for any other run.
_DEFAULT_DIA_TEMPLATE = (
    "/scratch/ulg/mast/eivanov/Output/CE2COAST_2006/"
    "Hindcast_CE2COAST_DIA_{year}_2c_atm3.nc"
)
_DEFAULT_HIS_TEMPLATE = (
    "/scratch/ulg/mast/eivanov/Output/CE2COAST_2006/"
    "Hindcast_CE2COAST_HIS_{year}_2c_atm3.nc"
)
_DEFAULT_AVG_TEMPLATE = (
    "/scratch/ulg/mast/eivanov/Output/CE2COAST_2006/"
    "Hindcast_CE2COAST_AVG_{year}_2c_atm3.nc"
)
_DEFAULT_YEARS = [2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2021, 2022, 2023]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot shallow-vs-deep seasonal temperature/primary-production "
            "scatter across multiple simulation years."
        )
    )
    parser.add_argument(
        "--dia-template", default=_DEFAULT_DIA_TEMPLATE,
        help="Format string with a {year} placeholder for the DIA "
             "(diagnostics, P_Production) NetCDF path",
    )
    parser.add_argument(
        "--his-template", default=_DEFAULT_HIS_TEMPLATE,
        help="Format string with a {year} placeholder for the HIS "
             "(history, boxcon_04) NetCDF path",
    )
    parser.add_argument(
        "--avg-template", default=_DEFAULT_AVG_TEMPLATE,
        help="Format string with a {year} placeholder for the AVG "
             "(averages, temp) NetCDF path",
    )
    parser.add_argument(
        "--years", type=int, nargs="+", default=_DEFAULT_YEARS,
        help=f"Simulation years to process (default: {_DEFAULT_YEARS})",
    )
    parser.add_argument(
        "--depth-threshold", type=float, default=DEFAULT_DEPTH_THRESHOLD_M,
        help="Bathymetric depth threshold (m) splitting shallow vs deep "
             "(default: %(default)s)",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("PP_temp_seq.png"),
        help="Output image path (default: %(default)s)",
    )
    parser.add_argument(
        "--print-seasonal-means", action="store_true",
        help="Print per-season mean primary production (shallow/deep) "
             "to stdout after plotting.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    series = extract_longterm_dynamics(
        years=args.years,
        path_template_dia=args.dia_template,
        path_template_his=args.his_template,
        path_template_avg=args.avg_template,
        depth_threshold_m=args.depth_threshold,
    )

    fig, _ = plot_shallow_vs_deep(series)
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved {args.output}")

    if args.print_seasonal_means:
        means = seasonal_mean_production(series)
        for season, vals in means.items():
            print(f"{season}: shallow={vals['shallow']:.4f}, deep={vals['deep']:.4f}")


if __name__ == "__main__":
    main()
