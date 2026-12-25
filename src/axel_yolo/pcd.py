"""Point loading, ported from axel-labeler `backend/src/axel_labler/pcd.py`.

The PCDs come with x along the vehicle (front +), y across it (sensor side at the smaller y) and
z up. The points are returned in the label frame `side_view` (axel-labeler label-format.md §1):
label x = -pcd y, label y = pcd x, label z = pcd z.
"""

from pathlib import Path

import numpy as np
from pypcd4 import PointCloud

FIELDS = ("x", "y", "z", "reflectivity")


def load_points(path: Path) -> np.ndarray:
    """(n, 4) float32 array [x, y, z, reflectivity] in the label frame.

    Rows with non-finite xyz are dropped; a missing or non-finite reflectivity becomes 0.
    """
    return convert(PointCloud.from_path(path).pc_data)


def convert(data: np.ndarray) -> np.ndarray:
    """Structured PCD data -> points in the label frame."""
    n = len(data)
    raw = np.zeros((n, 4), dtype=np.float32)
    names = data.dtype.names or ()
    for i, name in enumerate(FIELDS):
        if name in names:
            raw[:, i] = data[name]
    raw = raw[np.isfinite(raw[:, :3]).all(axis=1)]
    raw[~np.isfinite(raw[:, 3]), 3] = 0
    return np.column_stack([-raw[:, 1], raw[:, 0], raw[:, 2], raw[:, 3]]).astype(np.float32)
