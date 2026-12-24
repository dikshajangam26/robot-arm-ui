"""Turning a click in the 3D view into a point in the world. No Qt in here."""
from __future__ import annotations

import numpy as np


def ray_hits_plane(near, far, z: float = 0.0):
    """Where the line from `near` to `far` crosses the horizontal plane at height `z`, or None when it is parallel
    to the plane or crosses it behind the viewer."""
    near, far = np.asarray(near, float), np.asarray(far, float)
    d = far - near
    if abs(d[2]) < 1e-12:
        return None
    t = (z - near[2]) / d[2]
    if t < 0:
        return None
    return near + t * d
