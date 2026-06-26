"""
Command-line entry point for romscope months-of-stratification
climatology.

Example
-------
    python -m romscope.cli.stratification_climatology \\
        --grid-file Hindcast_CE2COAST_RST_2013_2c_mar_bcorr_uv.nc \\
        --mld-template "Hindcast_MLD_{year}_era5_Feb_2025.nc" \\
        --salt-template "Hindcast_CE2COAST_ftp_{year}_era5_hindcast_Feb_2025.nc" \\
        --years 1994 1995 1996 \\
        --output-dir ./figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

from romscope.io.stratification_climatology import (
    compute_stratification_climatology,
    load_grid_with_depth,
)
from romscope.plot.stratification_climatology import plot_stratification_climatology


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot months-of-stratification climatology with salinity boundary overlay."
    )
    parser.add_argument("--grid-file", type=Path, required=True,
                         help="NetCDF with lon_rho/lat_rho/mask_rho/h")
    parser.add_argument("--mld-template", required=True,
                         help="Format string with a {year} placeholder for the MLD NetCDF path")
    parser.add_argument("--salt-template", required=True,
                         help="Format string with a {year} placeholder for the surface/bottom "
                              "salinity NetCDF path")
    parser.add_argument("--years", type=int, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("MLD_months_of_stratification.png"))
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    grid, h = load_grid_with_depth(args.grid_file)
    months_count, salinity_boundary = compute_stratification_climatology(
        years=args.years,
        mld_path_template=args.mld_template,
        surface_bottom_salt_path_template=args.salt_template,
        h=h, mask=grid.mask,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig, _ = plot_stratification_climatology(grid, months_count, salinity_boundary)
    out = args.output_dir / args.output
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
