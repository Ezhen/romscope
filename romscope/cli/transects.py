"""
Command-line entry point for romscope transect transport bar charts.

Example
-------
    python -m romscope.cli.transects \\
        --grid-file Hindcast_CE2COAST_AVG_1994_2c_era5_bcorr.nc \\
        --currents-template "Hindcast_CE2COAST_ftp_{year}_mar_hindcast_Jan_2025.nc" \\
        --years 1993 1994 1995 \\
        --output-dir ./figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

from romscope.core.transects import SEASON_ORDER
from romscope.io.transects import compute_transect_transport_time_series, load_grid_with_bathymetry_and_angle
from romscope.plot.transects import plot_transect_bar_chart

TRANSECT_NAMES = (
    "dover", "noordwijk", "ns_north", "ns_north_outflow", "ns_skagerrak",
    "dogger_uk", "ijsselmeer_offshore", "denmark_offshore",
)
TRENCH_CANDIDATES = (
    "candidate_1_u_192_232_169_marked_bad_in_source",
    "candidate_2_u_193_235_172",
    "candidate_3_v_193_235_172_active_in_source",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute and plot volume transport across fixed grid transects."
    )
    parser.add_argument("--grid-file", type=Path, required=True,
                         help="NetCDF with lon_rho/lat_rho/mask_rho/h/angle (any one representative file)")
    parser.add_argument("--currents-template", required=True,
                         help="Format string with a {year} placeholder for monthly ubar/vbar NetCDF path")
    parser.add_argument("--years", type=int, nargs="+", required=True)
    parser.add_argument("--no-rotate", action="store_true",
                         help="Don't apply the grid-angle rotation (default: rotation is applied, "
                              "matching the original script's always-on angle_turn=True)")
    parser.add_argument("--trench-candidate", choices=TRENCH_CANDIDATES, default=None,
                         help="Also plot one of the 3 Trench transect candidate definitions "
                              "(see romscope.core.transects.compute_trench_transport docstring)")
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    grid, h, angle = load_grid_with_bathymetry_and_angle(args.grid_file)
    series = compute_transect_transport_time_series(
        years=args.years,
        path_template=args.currents_template,
        h=h, angle=angle,
        rotate=not args.no_rotate,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for transect in TRANSECT_NAMES:
        fig, _ = plot_transect_bar_chart(series, transect, ylabel="Sv")
        out = args.output_dir / f"Transect_{transect}.png"
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        print(f"Saved {out}")

    if args.trench_candidate:
        fig, _ = plot_transect_bar_chart(series, None, trench_candidate=args.trench_candidate, ylabel="Sv")
        out = args.output_dir / "Transect_trench.png"
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
