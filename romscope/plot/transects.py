"""
Per-transect transport bar charts.

Matches the panel style visible in the (lost) original visualization
script's output: one bar per season (+ Year, + optional Year(obs.)),
colored consistently, with error bars showing inter-annual std.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from romscope.io.transects import TransectTransportTimeSeries

# Matches the season color convention used elsewhere in this project
# (Long-term-dynamics_Shallow_and_Deep.py's `cc = ['c','y','g','m']`,
# Residual_currents.py's `cmap`) extended to 6 categories for this
# figure's Winter/Spring/Summer/Autumn/Year/Year(obs.) bars. Identified
# from the source PDF's described colors (cyan, orange, dark green,
# red, magenta, blue) -- these are matplotlib's basic single-letter
# color codes plus 'orange', not a named qualitative colormap; no
# exact palette match was found among standard matplotlib qualitative
# maps (Set2/Dark2/Set1/tab10), so this explicit list is used instead.
BAR_LABELS = ("Winter", "Spring", "Summer", "Autumn", "Year", "Year (obs.)")
BAR_COLORS = ("c", "orange", "g", "r", "m", "b")

# Season keys (lowercase, as used in romscope.core.transects) matching
# each bar label in order; 'Year (obs.)' has no corresponding model
# season key, since it's an observational reference value supplied
# separately, not computed from model output.
_BAR_SEASON_KEYS = ("winter", "spring", "summer", "autumn", "year")


def plot_transect_bar_chart(
    series: TransectTransportTimeSeries,
    transect: str,
    *,
    trench_candidate: str | None = None,
    observed_annual_value: float | None = None,
    title: str | None = None,
    ylabel: str = "Transport",
    figsize: tuple[float, float] = (5, 4),
):
    """Plot one transect's transport as a bar chart: one bar per
    season, plus Year, plus an optional Year (obs.) reference bar.

    Parameters
    ----------
    series:
        Output of ``romscope.io.transects.compute_transect_transport_time_series``.
    transect:
        Attribute name on TransectTransports (e.g. 'dover',
        'ns_north_outflow', 'dogger_uk') -- ignored if
        ``trench_candidate`` is given.
    trench_candidate:
        If given, plot one of the 3 Trench candidate definitions
        instead of a regular transect (see
        ``romscope.core.transects.compute_trench_transport`` for the
        valid candidate keys).
    observed_annual_value:
        If given, draw a 6th bar ('Year (obs.)') at this value, with
        no error bar (no inter-annual std for a single observed
        reference number). If not given, only 5 bars (Winter through
        Year) are drawn.
    title:
        Panel title (defaults to a titlecased version of ``transect``
        or ``trench_candidate``).
    ylabel:
        Y-axis label.

    Returns
    -------
    (fig, ax)
    """
    means, stds = [], []
    for season in _BAR_SEASON_KEYS:
        if trench_candidate is not None:
            mean, std = series.trench_mean_and_std(season, trench_candidate)
        else:
            mean, std = series.mean_and_std(transect, season)
        means.append(mean)
        stds.append(std)

    labels = list(BAR_LABELS[:5])
    colors = list(BAR_COLORS[:5])
    if observed_annual_value is not None:
        means.append(observed_annual_value)
        stds.append(0.0)
        labels.append(BAR_LABELS[5])
        colors.append(BAR_COLORS[5])

    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, color=colors, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title or (trench_candidate or transect).replace("_", " ").title())

    return fig, ax
