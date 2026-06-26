"""
Command-line entry point for romscope MLD-by-month comparison
(CMEMS vs ROMS wave/no-wave).

Example
-------
    python -m romscope.cli.mld_by_month \\
        --cmems-file cmems_mod_nws_phy-mld_....nc \\
        --nowav-file Hindcast_CE2COAST_AVG_2006_2c_mar_main_test_8nowav.nc \\
        --wav-file Hindcast_CE2COAST_AVG_2006_2c_mar_main_test_8wav.nc \\
        --output-dir ./figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

from romscope.io.mld_by_month import (
    DEFAULT_MONTH_INDICES,
    DEFAULT_MONTH_NAMES,
    compute_roms_mld,
    load_cmems_mld,
    load_grid,
)
from romscope.plot.mld_by_month import plot_mld_month_grid, plot_mld_panel


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot MLD-by-month maps: CMEMS, ROMS no-wave, ROMS wave."
    )
    parser.add_argument("--cmems-file", type=Path, required=True)
    parser.add_argument("--nowav-file", type=Path, required=True)
    parser.add_argument("--wav-file", type=Path, required=True)
    parser.add_argument("--layout", choices=["separate", "grid"], default="grid",
                         help="'separate' saves one PNG per month per source; 'grid' assembles "
                              "the 4 months into one 2x2 figure per source (matches the source "
                              "PDF's panel B layout -- default: %(default)s)")
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    grid = load_grid(args.nowav_file)

    cmems_fields, nowav_fields, wav_fields = {}, {}, {}
    lon_cmems = lat_cmems = None

    for month_idx, month_name in zip(DEFAULT_MONTH_INDICES, DEFAULT_MONTH_NAMES):
        lon_cmems, lat_cmems, cmems_fields[month_name] = load_cmems_mld(args.cmems_file, month_idx)
        nowav_fields[month_name], wav_fields[month_name] = compute_roms_mld(
            args.nowav_file, args.wav_file, month_idx,
        )

    if args.layout == "separate":
        for month_name in DEFAULT_MONTH_NAMES:
            fig, _ = plot_mld_panel(lon_cmems, lat_cmems, cmems_fields[month_name], month_name)
            out = args.output_dir / f"MLD_CMEMS_{month_name}.png"
            fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
            print(f"Saved {out}")

            fig, _ = plot_mld_panel(grid.lon, grid.lat, nowav_fields[month_name], month_name)
            out = args.output_dir / f"MLD_ROMS_nowave_{month_name}.png"
            fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
            print(f"Saved {out}")

            fig, _ = plot_mld_panel(grid.lon, grid.lat, wav_fields[month_name], month_name)
            out = args.output_dir / f"MLD_ROMS_wave_{month_name}.png"
            fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
            print(f"Saved {out}")
    else:
        fig, _ = plot_mld_month_grid(cmems_fields, lon_cmems, lat_cmems)
        out = args.output_dir / "MLD_CMEMS_grid.png"
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        print(f"Saved {out}")

        fig, _ = plot_mld_month_grid(nowav_fields, grid.lon, grid.lat)
        out = args.output_dir / "MLD_ROMS_nowave_grid.png"
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        print(f"Saved {out}")

        fig, _ = plot_mld_month_grid(wav_fields, grid.lon, grid.lat)
        out = args.output_dir / "MLD_ROMS_wave_grid.png"
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
