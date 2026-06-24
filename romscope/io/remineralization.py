"""
ROMS sediment carbon remineralization pathway extraction.

Reads vertically-integrated remineralization rates (oxic, denitrification,
anoxic pathways) at specific grid cells from ROMS history files, for
comparison against field observations (e.g. De Borger et al. 2021).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from netCDF4 import Dataset

SECONDS_PER_DAY = 86400.0


def extract_remineralization_pathways(
    history_file: str | Path,
    eta_index: np.ndarray,
    xi_index: np.ndarray,
    *,
    time_index: int,
    n_depth_layers: int,
    oxic_variables: tuple[str, str] = ("carrem_01", "carrem_02"),
    denitrification_variable: str = "carrem_04",
    anoxic_variable: str = "carrem_06",
) -> dict[str, np.ndarray]:
    """Extract depth-integrated oxic/denitrification/anoxic carbon
    remineralization rates at a set of grid cells, for one time index.

    Parameters
    ----------
    history_file:
        ROMS history NetCDF containing the carrem_* sediment diagenesis
        variables (dimensions typically [time, bed_layer, eta_rho, xi_rho]).
    eta_index, xi_index:
        Grid cell indices for each station (e.g. from
        ``romscope.core.grid_matching.find_nearest_water_cells``).
    time_index:
        Index into the time dimension (e.g. month-of-year index for a
        monthly-output file).
    n_depth_layers:
        Number of near-surface bed layers to sum over (the original
        script used the top 25 layers as a proxy for "upper 10cm" --
        this is a property of the sediment grid's layer thicknesses,
        not a universal constant, so it's a required argument here
        rather than a hidden default).
    oxic_variables:
        Two oxic remineralization pathway variables -- ``carrem_01``
        (microbial/MiOM remineralization) and ``carrem_02``
        (macrofaunal/MaOM remineralization) by default. Summed
        together, then denitrification and anoxic remineralization are
        subtracted, matching the original script's
        `carrem_01 + carrem_02 - denit - anoxic`. This subtraction is
        an overlap correction in the BGC module's internal accounting
        (carrem_01/02 apparently include some fraction already
        attributed to the denitrification/anoxic pathways elsewhere in
        the model), not a literal "total minus the other two pathways"
        derivation -- confirm the exact overlap mechanism against the
        BAMHBI/sediment module documentation if this matters for a
        publication-facing number, since this module only encodes the
        arithmetic, not the underlying BGC justification for it.
    denitrification_variable, anoxic_variable:
        Variable names for the other two pathways.

    Returns
    -------
    dict with keys 'oxic', 'denitrification', 'anoxic', each an array
    of shape (n_stations,), in mmol C m-2 d-1 (assuming the source
    variables are in mmol C m-2 s-1, converted via *86400).
    """
    eta_index = np.asarray(eta_index)
    xi_index = np.asarray(xi_index)
    n_stations = len(eta_index)

    with Dataset(history_file, "r") as nc:
        denit = np.array([
            np.sum(nc.variables[denitrification_variable][time_index, :n_depth_layers, eta_index[i], xi_index[i]])
            for i in range(n_stations)
        ]) * SECONDS_PER_DAY

        anoxic = np.array([
            np.sum(nc.variables[anoxic_variable][time_index, :n_depth_layers, eta_index[i], xi_index[i]])
            for i in range(n_stations)
        ]) * SECONDS_PER_DAY

        var_a, var_b = oxic_variables
        total_a_b = np.array([
            np.sum(
                nc.variables[var_a][time_index, :n_depth_layers, eta_index[i], xi_index[i]]
                + nc.variables[var_b][time_index, :n_depth_layers, eta_index[i], xi_index[i]]
            )
            for i in range(n_stations)
        ]) * SECONDS_PER_DAY

        oxic = total_a_b - denit - anoxic

    return {"oxic": oxic, "denitrification": denit, "anoxic": anoxic}
