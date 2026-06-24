"""
Long-term dynamics: shallow vs deep seasonal temperature/production scatter.

Reproduces the figure from `Long-term-dynamics_Shallow_and_Deep.py`:
for each output timestep across multiple simulation years, a point is
plotted at (mean water-column temperature, depth-integrated primary
production), colored by season, with shallow-region points as circles
and deep-region points as stars.
"""

from __future__ import annotations

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from romscope.io.longterm_dynamics import SEASON_ORDER, LongTermDynamicsTimeseries

SEASON_COLORS = {"Winter": "c", "Spring": "y", "Summer": "g", "Autumn": "m"}


def plot_shallow_vs_deep(
    series: LongTermDynamicsTimeseries,
    *,
    marker_size: float = 150,
    shallow_marker: str = "o",
    deep_marker: str = "*",
    xlabel: str = "Mean temperature of the water column (C)",
    ylabel: str = "Depth-integrated domain-averaged\nPrimary production (mmol N m-3)",
    figsize: tuple[float, float] = (10, 10),
):
    """Scatter plot of temperature vs primary production, shallow
    (circles) and deep (stars) regions overlaid, colored by season.

    Parameters
    ----------
    series:
        Output of ``romscope.io.longterm_dynamics.extract_longterm_dynamics``.
    marker_size, shallow_marker, deep_marker:
        Scatter marker styling.
    xlabel, ylabel:
        Axis labels (defaults match the original figure).
    figsize:
        Figure size in inches.

    Returns
    -------
    (fig, ax)
    """
    fig, ax = plt.subplots(figsize=figsize)

    for season in SEASON_ORDER:
        sel = np.array([s == season for s in series.season])
        color = SEASON_COLORS[season]
        ax.scatter(
            series.temp_shallow[sel], series.pp_shallow[sel],
            s=marker_size, color=color, marker=shallow_marker,
        )
        ax.scatter(
            series.temp_deep[sel], series.pp_deep[sel],
            s=marker_size, color=color, marker=deep_marker,
        )

    legend_handles = [mpatches.Patch(color=SEASON_COLORS[s], label=s) for s in SEASON_ORDER]
    ax.legend(handles=legend_handles, loc="best")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    return fig, ax


def seasonal_mean_production(series: LongTermDynamicsTimeseries) -> dict[str, dict[str, float]]:
    """Compute the per-season mean primary production for shallow and
    deep regions (the console-printed summary at the end of the
    original script).

    Note: the original script's printed summary multiplied each
    season's mean by 3 (``3*seq_shallow_mean[i]/number[i]``) -- despite
    the variable being named ``seq_*``, it actually accumulates
    ``pp_shallow``/``pp_deep`` values (a leftover variable-name reuse
    in the source script, not a sequestration number). The factor of 3
    itself is not derived from any unit conversion visible in the
    script and isn't reproduced here -- this function returns the
    plain per-season mean of primary production. Multiply by 3
    yourself if you need parity with the original printout, but
    confirm what that factor was meant to represent first.

    Returns
    -------
    dict like {'Winter': {'shallow': ..., 'deep': ...}, ...}
    """
    result = {}
    for season in SEASON_ORDER:
        sel = np.array([s == season for s in series.season])
        result[season] = {
            "shallow": float(np.mean(series.pp_shallow[sel])) if sel.any() else float("nan"),
            "deep": float(np.mean(series.pp_deep[sel])) if sel.any() else float("nan"),
        }
    return result
