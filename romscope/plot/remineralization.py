"""
Carbon remineralization: model-vs-observation comparison at field stations.

Refactored from `Remineralization_at_stations.py`. Compares ROMS
sediment carbon remineralization pathways (oxic, denitrification,
anoxic), averaged across simulation years, against field observations
(e.g. De Borger et al. 2021) at named stations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from romscope.core.grid_matching import StationGridMatch, find_nearest_water_cells
from romscope.core.types import GridData
from romscope.io.remineralization import extract_remineralization_pathways

PATHWAY_COLORS = {"oxic": "lightblue", "denitrification": "g", "anoxic": "brown"}
PATHWAY_ORDER = ("oxic", "denitrification", "anoxic")

DEFAULT_OBSERVATIONS_CSV = (
    Path(__file__).parent.parent / "data" / "remineralization_observations_de_borger_2021.csv"
)


@dataclass
class StationObservations:
    """Field station metadata + observed remineralization rates."""

    names: list[str]
    lon: np.ndarray
    lat: np.ndarray
    depth_m: np.ndarray
    porosity: np.ndarray
    observed: dict[str, np.ndarray]  # pathway -> (n_stations,)


def load_station_observations(
    observations_csv: str | Path = DEFAULT_OBSERVATIONS_CSV,
    *,
    exclude: list[str] | None = None,
) -> StationObservations:
    """Load field station observations from CSV.

    Parameters
    ----------
    observations_csv:
        CSV with columns name, lon, lat, depth_m, porosity,
        oxic_mmol_c_m2_d, denitrification_mmol_c_m2_d, anoxic_mmol_c_m2_d.
    exclude:
        Station names to drop (e.g. ``['F770']``, which the original
        analysis excluded as outside the model grid's domain).
    """
    df = pd.read_csv(observations_csv, comment="#")
    if exclude:
        df = df[~df["name"].isin(exclude)].reset_index(drop=True)

    return StationObservations(
        names=df["name"].tolist(),
        lon=df["lon"].to_numpy(dtype=float),
        lat=df["lat"].to_numpy(dtype=float),
        depth_m=df["depth_m"].to_numpy(dtype=float),
        porosity=df["porosity"].to_numpy(dtype=float),
        observed={
            "oxic": df["oxic_mmol_c_m2_d"].to_numpy(dtype=float),
            "denitrification": df["denitrification_mmol_c_m2_d"].to_numpy(dtype=float),
            "anoxic": df["anoxic_mmol_c_m2_d"].to_numpy(dtype=float),
        },
    )


@dataclass
class RemineralizationComparison:
    """Model-vs-observation remineralization rates at a set of stations.

    Model arrays (``model_*``) are means across simulation years; the
    matching ``model_*_yerr`` arrays are the standard deviation ACROSS
    YEARS at each station (not across stations) -- this distinguishes
    them from the original script's bug, where std was computed after
    the year axis had already been collapsed by the mean, yielding the
    across-station std mislabeled as a per-station year-to-year error
    bar. See ``compare_remineralization_at_stations`` for the fix.
    """

    station_names: list[str]
    observed: dict[str, np.ndarray]  # pathway -> (n_stations,)
    model_mean: dict[str, np.ndarray]  # pathway -> (n_stations,)
    model_yerr: dict[str, np.ndarray]  # pathway -> (n_stations,), std across years
    grid_match: StationGridMatch


def compare_remineralization_at_stations(
    grid: GridData,
    station_names: list[str],
    station_lon: np.ndarray,
    station_lat: np.ndarray,
    observed: dict[str, np.ndarray],
    history_files_by_year: dict[int, str | Path],
    *,
    time_index: int,
    n_depth_layers: int,
) -> RemineralizationComparison:
    """Match stations to the grid, extract model remineralization for
    each year, and aggregate (mean + std across years) for comparison
    against observations.

    Parameters
    ----------
    grid:
        Model grid (must have ``grid.mask`` set).
    station_names, station_lon, station_lat:
        Field station identifiers and coordinates.
    observed:
        dict with keys 'oxic', 'denitrification', 'anoxic', each an
        array of observed rates (mmol C m-2 d-1) matching
        ``station_names`` in order.
    history_files_by_year:
        Mapping of simulation year -> path to that year's ROMS history
        file. Multiple years are averaged (this is what the original
        script's ``years`` loop did).
    time_index, n_depth_layers:
        Passed through to ``extract_remineralization_pathways``.

    Returns
    -------
    RemineralizationComparison with both observed and model (mean +
    cross-year std) values.
    """
    grid_match = find_nearest_water_cells(station_lon, station_lat, grid, station_names)

    per_year = {pathway: [] for pathway in PATHWAY_ORDER}
    for year, history_file in history_files_by_year.items():
        extracted = extract_remineralization_pathways(
            history_file, grid_match.eta_index, grid_match.xi_index,
            time_index=time_index, n_depth_layers=n_depth_layers,
        )
        for pathway in PATHWAY_ORDER:
            per_year[pathway].append(extracted[pathway])

    model_mean, model_yerr = {}, {}
    for pathway in PATHWAY_ORDER:
        stacked = np.stack(per_year[pathway], axis=0)  # shape (n_years, n_stations)
        model_mean[pathway] = np.nanmean(stacked, axis=0)
        # std ACROSS YEARS (axis=0), per station -- computed on the
        # pre-collapse (n_years, n_stations) array, unlike the original
        # script which took std of the already-year-averaged array.
        model_yerr[pathway] = np.nanstd(stacked, axis=0)

    return RemineralizationComparison(
        station_names=list(station_names),
        observed=observed,
        model_mean=model_mean,
        model_yerr=model_yerr,
        grid_match=grid_match,
    )


def _stacked_bar(ax, x, values_by_pathway, *, yerr_by_pathway=None, width=0.5 * 0.65, label=False):
    bottom = np.zeros(len(x))
    for pathway in PATHWAY_ORDER:
        yerr = yerr_by_pathway[pathway] if yerr_by_pathway is not None else None
        ax.bar(
            x, values_by_pathway[pathway], width, bottom=bottom,
            color=PATHWAY_COLORS[pathway],
            label=pathway.capitalize() if label else None,
            yerr=yerr,
        )
        bottom = bottom + values_by_pathway[pathway]
    return bottom  # final bottom == total, useful for percent normalisation


def plot_remineralization_comparison(
    comparison: RemineralizationComparison,
    *,
    as_percent: bool = False,
    title: str | None = None,
):
    """Plot paired stacked bars: observed vs model remineralization by
    pathway, per station.

    Parameters
    ----------
    comparison:
        Output of ``compare_remineralization_at_stations``.
    as_percent:
        If True, normalise each station's stack to 100% (matches the
        original script's second figure).
    title:
        Plot title; a sensible default is used if not given.

    Returns
    -------
    (fig, ax)
    """
    fig, ax = plt.subplots()

    n = len(comparison.station_names)
    ind = np.arange(n) * 1.3
    bar_width = 0.5

    observed = comparison.observed
    model_mean = comparison.model_mean
    model_yerr = comparison.model_yerr

    if as_percent:
        obs_total = sum(observed[p] for p in PATHWAY_ORDER)
        model_total = sum(model_mean[p] for p in PATHWAY_ORDER)
        observed = {p: 100 * observed[p] / obs_total for p in PATHWAY_ORDER}
        model_mean = {p: 100 * model_mean[p] / model_total for p in PATHWAY_ORDER}
        # yerr doesn't get rescaled in the original script either branch;
        # percent-of-total error bars would need error propagation through
        # the normalisation, which the source script never did -- omit
        # rather than silently fabricate a propagated uncertainty.
        model_yerr = None
        ylabel = "%"
    else:
        ylabel = "mmol C m-2 d-1"

    _stacked_bar(ax, ind, observed, width=bar_width * 0.65, label=True)
    _stacked_bar(ax, ind + bar_width * 0.7, model_mean, yerr_by_pathway=model_yerr, width=bar_width * 0.65)

    ax.set_title(title or "Carbon remineralization (observed vs. model)")
    ax.set_xticks(ind + bar_width * 0.7)
    ax.set_xticklabels(comparison.station_names)
    ax.legend(loc="best")
    ax.set_ylabel(ylabel)
    ax.autoscale_view()

    return fig, ax
