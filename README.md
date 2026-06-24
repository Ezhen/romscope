# romscope

ROMS-centric model output visualization and validation toolbox for
North Sea coupled hydrodynamic-biogeochemical-sediment modelling
(CE2COAST_BGC). Built incrementally from a collection of one-off
plotting/analysis scripts; refactored into a tested, installable
Python package with a shared internal data model, cartopy-based
mapping, and a CLI per analysis type.

ROMS-specific at its core (`romscope.io`), with the plotting and
comparison logic (`romscope.plot`, `romscope.core`) deliberately kept
model-agnostic via a small shared dataclass contract
(`romscope.core.types`), so other models (COHERENS, NEMO) could be
added later as their own `io` adapters without touching plotting code.

Kept separate from `nsval`/`bcsmon` (validation statistics, station
monitoring) -- different purpose and audience.

## Install

```bash
git clone <repo-url>
cd romscope
pip install -e .
pip install pytest  # for running the test suite
```

Some modules need `pytides` (tidal harmonic decomposition) and
`shapely` (index-space domain masking) -- install as needed for the
tides/currents/oxic_remineralization modules:

```bash
pip install shapely
# pytides: see Known limitations below
```

## Quick check after install

```bash
python -m pytest tests/ -v          # 49 tests as of this writing
python -m romscope.cli.grid_extent --help
python -m romscope.cli.mud_content --help
python -m romscope.cli.remineralization --help
python -m romscope.cli.longterm_dynamics --help
python -m romscope.cli.oxic_remineralization --help
python -m romscope.cli.burial_efficiency --help
python -m romscope.cli.sst_bias --help
python -m romscope.cli.tides --help
python -m romscope.cli.currents --help
```

## Layout

```
romscope/                   <- repo root: pyproject.toml, README, tests/
└── romscope/                <- the installable package (import romscope)
    ├── core/                 shared dataclasses + cross-cutting utilities
    │   ├── types.py            GridData, FieldData, StationSet
    │   ├── stations.py         generic CSV station loader
    │   ├── grid_matching.py    nearest-water-cell lookup (KDTree-based)
    │   ├── index_masking.py    grid-index-space polygon exclusion zones
    │   ├── time_coords.py      CF-convention time units parsing
    │   └── tidal_decomposition.py   pytides wrapper (SSH + current speed)
    ├── io/                   ROMS NetCDF readers, one module per analysis
    ├── plot/                 plotting functions, one module per analysis,
    │   │                     consuming only romscope.core types
    │   └── basemap_cartopy.py  shared cartopy figure/axes setup
    ├── cli/                  one CLI module per analysis (argparse)
    └── data/                 domain CSVs, named by domain (*_north_sea.csv)
```

## Modules

| Analysis | io | plot | cli | Source script(s) |
|---|---|---|---|---|
| Grid bathymetry + rivers + stations | `roms.py` | `grid_extent.py` | `grid_extent.py` | `Grid_extent.py` |
| Mud fraction / sediment bed type | `roms.py` | `mud_content.py` | `mud_content.py` | `Plot_mud_content.py` |
| Carbon remineralization at stations | `remineralization.py` | `remineralization.py` | `remineralization.py` | `Remineralization_at_stations.py` |
| Shallow vs deep seasonal dynamics | `longterm_dynamics.py` | `longterm_dynamics.py` | `longterm_dynamics.py` | `Long-term-dynamics_Shallow_and_Deep.py` |
| Oxic remineralization (seasonal maps) | `oxic_remineralization.py` | `oxic_remineralization.py` | `oxic_remineralization.py` | `Oxic_remineralization_spatial.py` |
| Carbon burial efficiency (seasonal + annual) | `burial_efficiency.py` | `burial_efficiency.py` | `burial_efficiency.py` | `Carbon_storage_by_season.py` |
| SST bias vs satellite | `sst_bias.py` | `sst_bias.py` | `sst_bias.py` | `SST_bias_satellite_roms.py` |
| Tidal amplitude (M2/S2, TPXO or ROMS) | `tides.py` | `tides.py` | `tides.py` | `Tides_Amp_TPXO.py`, `Tides_Amp_ROMS.py` |
| Tidal current speed (M2/S2, TPXO or ROMS) | `currents.py` | `currents.py` | `currents.py` | `Tidal_currents.py` |

## cartopy offline caching

`cfeature.COASTLINE`/`BORDERS`/`RIVERS` download Natural Earth
shapefiles from GitHub on first use, caching in
`~/.local/share/cartopy/`. NIC5/CECI compute nodes likely have no
general internet egress -- pre-cache from a machine that does, then:

```bash
rsync -av ~/.local/share/cartopy/ <cluster>:~/.local/share/cartopy/
```

## Known fixes vs. the original scripts

- **Bed-type classification boundary bug** (`mud_content`): the
  original's sequential overwrite put exactly 30.0% mud fraction in
  the wrong class. Fixed with `np.select` on the original array;
  regression-tested.
- **Station name typo**: `'0190'` (digit zero) corrected to `'O190'`
  (letter O) wherever this station list is used.
- **Year-to-year error bars** (`remineralization`): the original
  computed std *after* collapsing the year axis with the mean,
  yielding a single across-station scalar mislabeled as a per-station
  error bar. Fixed to compute std across years, per station, before
  collapsing; regression-tested.
- **Nearest-water-cell lookup** (`remineralization` station matching):
  replaced a per-station, per-iteration KDTree rebuild (which only
  worked because of an unstated dependency on which grid corner
  happened to be land) with a single upfront KDTree over water cells
  only.
- **Shallow/deep label swap** (`longterm_dynamics`): the original's
  `pp_deep`/`pp_shallow` variables were computed with each other's
  masks. Confirmed and fixed against the convention used consistently
  in sibling scripts (`Long-term-dynamics_Seasonal.py`,
  `_Annual.py`) and against the physical expectation that shallow
  coastal water has a wider seasonal temperature range than deep
  water; regression-tested.
- **SST/satellite month matching** (`sst_bias`): replaced a fixed
  `i*30:i*30+30` index-stride approximation of "this calendar month"
  with calendar-date matching, using each file's own CF time units
  (dynamically parsed, not hardcoded) -- verified with a
  constructed-zero-bias test where correct matching is provable
  exactly, not just plausible.
- **Depth contour sign convention** (`grid_extent`/`mud_content`):
  bathymetry contour levels given as positive depth magnitudes are
  negated *and sorted* internally (negating an increasing list gives
  a decreasing one, which matplotlib rejects).

## Open items

- **Third mud-content figure variant**: `Mud_content_with_stations.pdf`
  (0-1024 colorbar, different station label style) doesn't match
  either reproduced variant in `Plot_mud_content.py`. Not built --
  source variable/script unconfirmed. See TODO in
  `romscope/plot/mud_content.py`.
- **pytides could not be installed/run during development** (Python
  2-only; common Python 3 forks failed to build in the dev sandbox).
  `romscope.core.tidal_decomposition`'s pytides-calling code is
  written against the documented API and tested against a mock
  matching that API's shape, NOT against the real library. Confirm
  it runs correctly in your actual pytides environment before relying
  on tides/currents output for a publication figure. In particular,
  check whether `lookup_mode='index'` (fixed M2/S2 positions, the
  current default, trusted per Eugene's instruction) agrees with
  `lookup_mode='name'` (constituent-name lookup) on real decomposition
  output -- pytides' own docs/examples consistently extract
  constituents by name, not fixed position, so this is worth a direct
  check.
- **Tidal ellipse vs current speed proxy**: `current_speed_from_uv`
  (in `tidal_decomposition.py`) computes `sqrt(u_amp^2 + v_amp^2)`,
  matching the original scripts exactly -- but both original scripts
  also `import ellipse` without ever calling it, suggesting a more
  rigorous tidal-ellipse parameter (which would also need the u/v
  phase relationship) may have been intended at some point. Not
  implemented here; flagged for follow-up if needed.
- **M2/S2 record-length warning**: `Tides_Amp_ROMS.py`/
  `Tidal_currents.py` used short time windows (74 hourly steps, or
  ~20 steps after 5x subsampling) for harmonic decomposition.
  `romscope.core.tidal_decomposition.check_record_length` warns when
  the record is likely too short to cleanly separate M2 from S2
  (~30 days recommended); it does not block execution.

## Development notes

Every `io`/`core` module is tested against synthetic NetCDF fixtures
(see `tests/conftest.py` and per-test fixtures) rather than real
CECI/NIC5 data, since that data isn't available outside the cluster.
Where possible, tests use constructed inputs with a hand-calculable
expected output (exact-value assertions), not just plausibility
checks -- e.g. `test_burial_efficiency.py`'s constant-input test,
`test_sst_bias.py`'s zero-bias-by-construction test. If you hand-edit
a module, re-run the matching test file and, ideally, a real-data
smoke test before trusting new output for a figure.
