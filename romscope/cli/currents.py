"""
Command-line entry point for romscope tidal current speed maps.

Examples
--------
    # TPXO / pre-computed reference
    python -m romscope.cli.currents --source tpxo \\
        --tides-file Tides_NS_TEST_Jerlov_3.nc --grid-file grid.nc \\
        --output-dir ./figures --label A

    # ROMS harmonic decomposition (slow -- use checkpointing)
    python -m romscope.cli.currents --source roms \\
        --history-file Hindcast_CE2COAST_HIS_1993_2c_era5.nc \\
        --time-stride 5 --checkpoint-path currents_checkpoint.json \\
        --output-dir ./figures --label B
"""

from __future__ import annotations

import argparse
from pathlib import Path

from romscope.io.currents import load_grid, load_roms_uv_and_decompose, load_tpxo_current_speed
from romscope.plot.currents import plot_tidal_current_speed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot tidal current speed maps (M2, optionally S2).")
    parser.add_argument("--source", choices=["tpxo", "roms"], required=True)
    parser.add_argument("--tides-file", type=Path, help="[tpxo] NetCDF with tide_Cmax")
    parser.add_argument("--grid-file", type=Path, required=True,
                         help="NetCDF with lon_rho/lat_rho (mask_rho optional)")
    parser.add_argument("--history-file", type=Path, help="[roms] ROMS history NetCDF with u_eastward/v_northward")
    parser.add_argument("--time-stride", type=int, default=5,
                         help="[roms] Use every Nth timestep (default: %(default)s, matching the original script)")
    parser.add_argument("--compute-s2", action="store_true",
                         help="[roms] Also compute S2 current speed (default: off, matching the original script)")
    parser.add_argument("--lookup-mode", choices=["index", "name"], default="index")
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--label", default=None, help="In-panel label, e.g. 'A' or 'B'")
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--prefix", default=None,
                         help="Output filename prefix (default: 'TPXO_currents' or 'ROMS_currents' "
                              "depending on --source)")
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    grid = load_grid(args.grid_file)

    if args.source == "tpxo":
        if args.tides_file is None:
            parser.error("--source tpxo requires --tides-file")
        field = load_tpxo_current_speed(args.tides_file)
        prefix = args.prefix or "TPXO_currents"
    else:
        if args.history_file is None:
            parser.error("--source roms requires --history-file")
        field = load_roms_uv_and_decompose(
            args.history_file, time_stride=args.time_stride,
            compute_s2=args.compute_s2, lookup_mode=args.lookup_mode,
            checkpoint_path=args.checkpoint_path,
        )
        prefix = args.prefix or "ROMS_currents"

    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig, _ = plot_tidal_current_speed(grid, field, "M2", show_label=args.label)
    out = args.output_dir / f"{prefix}_M2.png"
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved {out}")

    if field.s2_speed is not None:
        fig, _ = plot_tidal_current_speed(grid, field, "S2", show_label=args.label)
        out = args.output_dir / f"{prefix}_S2.png"
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
