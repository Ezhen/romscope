"""
Command-line entry point for romscope carbon burial efficiency maps.

Example
-------
    python -m romscope.cli.burial_efficiency \\
        --his-template "/path/.../Hindcast_CE2COAST_HIS_{year}_2c_atm3.nc" \\
        --avg-template "/path/.../Hindcast_CE2COAST_AVG_{year}_2c_atm3.nc" \\
        --years 2000 2001 2002 2021 2022 2023 \\
        --layout combined --output Burial_efficiency.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

from romscope.io.burial_efficiency import (
    SEASON_ORDER,
    extract_seasonal_burial_fields,
    load_grid,
)
from romscope.plot.burial_efficiency import (
    plot_burial_efficiency_grid,
    plot_burial_efficiency_panel,
)

_DEFAULT_YEARS = [2000, 2001, 2002, 2003, 2004, 2005, 2006, 2021, 2022, 2023]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot seasonal (and annual) carbon burial efficiency maps."
    )
    parser.add_argument("--his-template", required=True,
                         help="Format string with a {year} placeholder for the HIS NetCDF path")
    parser.add_argument("--avg-template", required=True,
                         help="Format string with a {year} placeholder for the AVG NetCDF path")
    parser.add_argument("--years", type=int, nargs="+", default=_DEFAULT_YEARS,
                         help=f"Simulation years to include (default: {_DEFAULT_YEARS})")
    parser.add_argument("--layout", choices=["separate", "combined"], default="separate",
                         help="'separate' saves one PNG per panel (matches the original script's "
                              "actual behaviour); 'combined' assembles all 5 panels with a shared "
                              "colorbar into one figure (matches the look of the source PDF, which "
                              "appears to have been assembled this way, possibly in PowerPoint -- "
                              "default: %(default)s)")
    parser.add_argument("--output-dir", type=Path, default=Path("."),
                         help="Output directory (default: current directory)")
    parser.add_argument("--output", type=Path, default=Path("Burial_efficiency_combined.png"),
                         help="Output filename for --layout combined (default: %(default)s)")
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    grid = load_grid(args.his_template.format(year=args.years[0]))
    result = extract_seasonal_burial_fields(
        years=args.years,
        path_template_his=args.his_template,
        path_template_avg=args.avg_template,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.layout == "separate":
        for season in (*SEASON_ORDER, "Annual"):
            fig, _ = plot_burial_efficiency_panel(grid, result.burial_efficiency[season], season)
            out = args.output_dir / f"Burial_efficiency_{season}.png"
            fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
            print(f"Saved {out}")
    else:
        fig, _ = plot_burial_efficiency_grid(grid, result.burial_efficiency)
        out = args.output_dir / args.output
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
