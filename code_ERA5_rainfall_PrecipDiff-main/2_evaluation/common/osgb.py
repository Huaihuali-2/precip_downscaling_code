"""OSGB grid helpers shared by composite / map figures."""
from __future__ import annotations

from typing import Tuple

import numpy as np

OSGB_X_LEFT = -177720.2
OSGB_X_RIGHT = 833391.0
OSGB_Y_BOTTOM = -15992.8
OSGB_Y_TOP = 1355818.3


def create_coordinate_grids(data_shape: Tuple[int, int]):
    """Create OSGB cell-edge coordinates for pcolormesh."""
    x_left, x_right = OSGB_X_LEFT, OSGB_X_RIGHT
    y_bottom, y_top = OSGB_Y_BOTTOM, OSGB_Y_TOP
    nrows, ncols = data_shape

    def get_edges(arr):
        edges = np.zeros(len(arr) + 1)
        edges[1:-1] = (arr[:-1] + arr[1:]) / 2
        edges[0] = arr[0] - (arr[1] - arr[0]) / 2
        edges[-1] = arr[-1] + (arr[-1] - arr[-2]) / 2
        return edges

    x_centers = np.linspace(x_left, x_right, ncols)
    y_centers = np.linspace(y_top, y_bottom, nrows)
    return get_edges(x_centers), get_edges(y_centers)
