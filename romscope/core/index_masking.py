"""
Grid index-space exclusion zone masking.

Some romscope analyses need to exclude a known problematic patch of
the grid (e.g. a region outside the model's valid domain, or affected
by a boundary/forcing artifact) that isn't expressible as a simple
bathymetry or land-mask condition -- it's defined directly in grid
index space (eta, xi), not lon/lat.
"""

from __future__ import annotations

import numpy as np
from shapely.geometry import Point, Polygon


def build_index_polygon_mask(
    grid_shape: tuple[int, int],
    polygon_vertices_eta_xi: list[tuple[float, float]],
    search_eta_range: tuple[int, int],
    search_xi_range: tuple[int, int],
) -> np.ndarray:
    """Build a boolean mask (True = inside the excluded polygon) over a
    grid, where the polygon is defined directly in (eta, xi) index
    space rather than lon/lat.

    This is a direct port of the polygon exclusion in
    `Oxic_remineralization_spatial.py`, which masks out a specific
    quadrilateral patch of grid cells -- per Eugene, a region outside
    the valid model domain (not a land/bathymetry condition, hence
    defined in index space rather than via mask_rho or h).

    Parameters
    ----------
    grid_shape:
        (n_eta, n_xi) shape of the full grid.
    polygon_vertices_eta_xi:
        Polygon vertices as (eta, xi) tuples, in the order Shapely
        expects (will be closed automatically if not already).
    search_eta_range, search_xi_range:
        (min, max) index ranges to test -- only cells in this box are
        checked (matches the original script's restricting the
        point-in-polygon test to a small index window around the
        polygon, rather than testing the whole grid, for speed).

    Returns
    -------
    Boolean array of shape grid_shape, True where the cell center
    (taken as the integer (eta, xi) index itself, matching the
    original script's convention) falls inside the polygon.
    """
    polygon = Polygon(polygon_vertices_eta_xi)
    mask = np.zeros(grid_shape, dtype=bool)

    eta_min, eta_max = search_eta_range
    xi_min, xi_max = search_xi_range
    for i in range(eta_min, eta_max):
        for j in range(xi_min, xi_max):
            if Point(i, j).within(polygon):
                mask[i, j] = True
    return mask


# The specific exclusion zone from Oxic_remineralization_spatial.py --
# per Eugene, a region outside the valid model domain. Bundled as a
# named default so it isn't lost if the script is reused, but it's
# specific to this grid/domain and should be re-derived (or set to
# None / an empty mask) for any other grid.
CE2COAST_INVALID_DOMAIN_POLYGON_ETA_XI = [(224, 0), (239, 0), (239, 34), (224, 23)]
CE2COAST_INVALID_DOMAIN_SEARCH_ETA_RANGE = (220, 240)
CE2COAST_INVALID_DOMAIN_SEARCH_XI_RANGE = (0, 40)


def ce2coast_invalid_domain_mask(grid_shape: tuple[int, int]) -> np.ndarray:
    """Convenience wrapper building the specific CE2COAST_2006
    invalid-domain exclusion mask used in the original script."""
    return build_index_polygon_mask(
        grid_shape,
        CE2COAST_INVALID_DOMAIN_POLYGON_ETA_XI,
        CE2COAST_INVALID_DOMAIN_SEARCH_ETA_RANGE,
        CE2COAST_INVALID_DOMAIN_SEARCH_XI_RANGE,
    )
