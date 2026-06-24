"""
Command-line entry point for romscope tidal amplitude maps.

Supports two data sources: a pre-computed reference (TPXO-style) tide
file, or harmonic decomposition of ROMS sea surface height.

Examples
--------
    # TPXO / pre-computed reference
    python -m romscope.cli.tides --source tpxo \\
        --tides-file Tides_GRANDPARENT.nc --grid-file NS_TEST_3_Jerlov.nc \\
        --output-dir ./figures

    # ROMS harmonic decomposition (slow -- use checkpointing)
    python -m romscope.cli.tides --source roms \\
        --history-file Hindcast_CE2COAST_HIS_1993_2c_era5_bcorr.nc \\
        --n-timesteps 74 --checkpoint-path tides_checkpoint.json \\
        --output-dir ./figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

from romscope.io.tides import load_grid, load_roms_zeta_and_decompose, load_tpxo_constituents
from romscope.plot.tides import plot_tidal_amplitude


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot tidal constituent (M2/S2) amplitude maps.")
    parser.add_argument("--source", choices=["tpxo", "roms"], required=True,
                         help="Data source: pre-computed reference tides, or ROMS decomposition")

    # TPXO path
    parser.add_argument("--tides-file", type=Path,
                         help="[tpxo] NetCDF with tide_Eamp/tide_Ephase")
    parser.add_argument("--grid-file", type=Path, required=True,
                         help="ROMS grid NetCDF with lon_rho/lat_rho/mask_rho")

    # ROMS path
    parser.add_argument("--history-file", type=Path,
                         help="[roms] ROMS history NetCDF with zeta")
    parser.add_argument("--n-timesteps", type=int, default=None,
                         help="[roms] Number of timesteps to use from the start of the file "
                              "(default: full record). The original script used 74 -- likely "
                              "a quick-test slice; expect a record-length warning if too short "
                              "to separate M2/S2 cleanly.")
    parser.add_argument("--lookup-mode", choices=["index", "name"], default="index",
                         help="[roms] How to identify M2/S2 in the decomposition result -- "
                              "'index' trusts fixed positions (default, matches the original "
                              "script), 'name' looks up by constituent name (more robust to "
                              "reordering, see romscope.core.tidal_decomposition docstring)")
    parser.add_argument("--checkpoint-path", type=Path, default=None,
                         help="[roms] Resumable checkpoint file -- strongly recommended for a "
                              "full-grid decomposition, which can take a long time")

    parser.add_argument("--output-dir", type=Path, default=Path("."),
                         help="Output directory (default: current directory)")
    parser.add_argument("--prefix", default="Tides",
                         help="Output filename prefix (default: %(default)s)")
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    grid = load_grid(args.grid_file)

    if args.source == "tpxo":
        if args.tides_file is None:
            parser.error("--source tpxo requires --tides-file")
        field = load_tpxo_constituents(args.tides_file)
    else:
        if args.history_file is None:
            parser.error("--source roms requires --history-file")
        field = load_roms_zeta_and_decompose(
            args.history_file,
            n_timesteps=args.n_timesteps,
            lookup_mode=args.lookup_mode,
            checkpoint_path=args.checkpoint_path,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for constituent in ("M2", "S2"):
        fig, _ = plot_tidal_amplitude(grid, field, constituent)
        out = args.output_dir / f"{args.prefix}_amplitudes_{constituent}.png"
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
