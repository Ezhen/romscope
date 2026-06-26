"""
Chlorophyll derived from phytoplankton biomass via a light- and
nutrient-dependent Chl:C ratio.

Refactored from the shared logic in `chlorophyll_roms_only.py` and
`chlorophyll_cmems.py`. Both scripts derive chlorophyll the same way:

    chl = phytoplankton_C * CARBON_TO_CHL_FACTOR * nutrient_limitation
          * light_scaling

rather than reading a chlorophyll variable directly (an alternative
the cmems script also supports via its ``correction=False`` path, not
implemented here per Eugene -- this module is the phytoplankton-derived
method only).
"""

from __future__ import annotations

import numpy as np

# Carbon-to-chlorophyll conversion factor (phytoplankton biomass units
# -> chlorophyll units). Ported as a named constant; this is a model
# calibration choice, not a universal biological constant -- the
# original script's inline comment flags the related half-saturation
# constant as something to revisit ("CHANGE HALF-SAT CONSTANT IF
# NECESSARY"), so treat both as tunable, not fixed truths.
CARBON_TO_CHL_FACTOR = 62.0

# Base Chl:C ratio before nutrient/light scaling is applied.
BASE_CHL_C_RATIO = 0.05

# Half-saturation constant for the nutrient (NO3) limitation term,
# Michaelis-Menten style: nutr / (HALF_SAT + nutr). The original uses
# HALF_SAT=1 implicitly (`nutr / (1 + nutr)`) and flags this exact
# value as something to potentially change -- exposed as a parameter
# here rather than hardcoded, so it's easy to revisit without editing
# the function body.
DEFAULT_NUTRIENT_HALF_SATURATION = 1.0

# Sanity cap: chlorophyll values above this are treated as
# non-physical and set to NaN. The original scripts INTENDED this
# (`chl_sp0[chl_sp0>40] == np.nan`) but the line used '==' instead of
# '=', so it silently never executed in either source script -- this
# is a confirmed, deliberate fix (not present in the original's actual
# behaviour), see romscope README for context.
DEFAULT_CHL_SANITY_CAP = 40.0


def light_scaling_factor(latitude_deg: np.ndarray, reference_latitude_deg: float = 52.0) -> np.ndarray:
    """Latitude-dependent light availability scaling, normalised to
    1.0 at ``reference_latitude_deg``.

    Uses ``1 - exp(-0.1*cos(lat))`` as a simple day-length/light-
    availability proxy (the original script's formula, not derived or
    re-justified here -- it produces a sensible monotonic decrease
    from equator to pole, confirmed numerically during development,
    but is a simplified proxy rather than a rigorously derived
    irradiance model).
    """
    lat_rad = np.deg2rad(latitude_deg)
    ref_rad = np.deg2rad(reference_latitude_deg)
    light = 1 - np.exp(-0.1 * np.cos(lat_rad))
    light_ref = 1 - np.exp(-0.1 * np.cos(ref_rad))
    return light / light_ref


def nutrient_limitation(
    nutrient_concentration: np.ndarray,
    half_saturation: float = DEFAULT_NUTRIENT_HALF_SATURATION,
) -> np.ndarray:
    """Michaelis-Menten nutrient limitation term: N / (Ks + N)."""
    return nutrient_concentration / (half_saturation + nutrient_concentration)


def chlorophyll_from_phytoplankton(
    phytoplankton: np.ndarray,
    nutrient_concentration: np.ndarray,
    latitude_deg: np.ndarray,
    *,
    reference_latitude_deg: float = 52.0,
    half_saturation: float = DEFAULT_NUTRIENT_HALF_SATURATION,
    base_chl_c_ratio: float = BASE_CHL_C_RATIO,
    carbon_to_chl_factor: float = CARBON_TO_CHL_FACTOR,
    sanity_cap: float | None = DEFAULT_CHL_SANITY_CAP,
) -> np.ndarray:
    """Derive chlorophyll from phytoplankton biomass, nutrient
    concentration, and latitude (light availability).

    Parameters
    ----------
    phytoplankton:
        Phytoplankton biomass field (model units).
    nutrient_concentration:
        NO3 (or equivalent) concentration field, same shape.
    latitude_deg:
        Latitude (degrees), same shape (or broadcastable) as the
        biomass field.
    reference_latitude_deg:
        Latitude where light_scaling_factor == 1.0 (default 52.0,
        matching the original).
    half_saturation:
        Nutrient half-saturation constant (default 1.0, matching the
        original's implicit ``nutr/(1+nutr)`` -- flagged in the
        original as something to potentially tune).
    base_chl_c_ratio, carbon_to_chl_factor:
        Model calibration constants (defaults match the original
        exactly).
    sanity_cap:
        Values above this are set to NaN (default 40.0 -- this is the
        FIXED version of the original's no-op `==` bug; pass None to
        disable and match the original's actual, bug-induced
        behaviour of never capping).

    Returns
    -------
    Chlorophyll field, same shape as ``phytoplankton``.
    """
    koeff = base_chl_c_ratio * nutrient_limitation(nutrient_concentration, half_saturation)
    scale_light = light_scaling_factor(latitude_deg, reference_latitude_deg)
    chl = phytoplankton * carbon_to_chl_factor * koeff * scale_light

    if sanity_cap is not None:
        chl = np.where(chl > sanity_cap, np.nan, chl)

    return chl


def vertically_integrated_mean(
    field_by_layer: np.ndarray,
    cs_w: np.ndarray,
    h: np.ndarray,
    n_bottom_layers: int,
) -> np.ndarray:
    """Depth-weighted mean of a field over the bottom-most
    ``n_bottom_layers`` sigma layers (the original script's
    ``thick=True`` path).

    Parameters
    ----------
    field_by_layer:
        3D field, shape (n_layers, eta, xi) -- e.g. NO3 or
        phytoplankton at the relevant timestep, all layers.
    cs_w:
        ROMS stretched vertical coordinate at layer interfaces
        (w-points), full length.
    h:
        Bathymetry (2D, eta, xi).
    n_bottom_layers:
        Number of layers (from the surface end of the array, i.e. the
        LAST ``n_bottom_layers`` entries -- ROMS layer 0 is the
        bottom, layer -1 is the surface, so "last N" here means the N
        layers nearest the surface, matching the original's
        ``[-6:]``/``[-7:-1]`` slicing) to depth-average over.

    Returns
    -------
    2D depth-weighted mean field.

    Notes
    -----
    Confirmed numerically equivalent to the standard
    ``(Cs_w[1:] - Cs_w[:-1])[-n_bottom_layers:]`` thickness calculation
    used elsewhere in romscope (e.g. ``longterm_dynamics``) -- the
    original script's ``Cs_w[-n:] - Cs_w[-(n+1):-1]`` slicing is just a
    more obscure way of writing the same consecutive-difference
    thicknesses, restricted to the top N layers nearest the surface.
    """
    csw = cs_w[-n_bottom_layers:] - cs_w[-(n_bottom_layers + 1):-1]
    v = csw[:, np.newaxis, np.newaxis] * h[np.newaxis, :, :]
    weighted_sum = np.nansum(v * field_by_layer[-n_bottom_layers:], axis=0)
    return weighted_sum / np.nansum(v, axis=0)
