"""Step 12: helpers for previewing a planned movement. No Qt and no ROS in here."""
from __future__ import annotations

import numpy as np

from core.backend.base import Trajectory


def sample(trajectory: Trajectory, t: float) -> dict:
    """The joint values at time `t` seconds (clamped to the start and the end), by straight-line blending between points."""
    times = np.asarray(trajectory.times, dtype=float)
    t = float(min(max(t, times[0]), times[-1]))
    i = int(np.searchsorted(times, t, side="right"))
    if i >= len(times):
        return trajectory.point(len(times) - 1)
    if i == 0:
        return trajectory.point(0)
    span = times[i] - times[i - 1]
    f = 0.0 if span <= 0 else (t - times[i - 1]) / span
    q = (1 - f) * trajectory.positions[i - 1] + f * trajectory.positions[i]
    return {n: float(v) for n, v in zip(trajectory.joint_names, q)}


def joint_distance(a: dict, b: dict) -> float:
    """Largest difference of any shared joint (radians or metres)."""
    shared = set(a) & set(b)
    return max((abs(a[n] - b[n]) for n in shared), default=0.0)


def describe_pose_short(values: dict, angular: set | None = None) -> str:
    """One line such as 'j1 11.5°, j2 34.4° ...' for the Start and Goal labels."""
    parts = []
    for n, v in values.items():
        if angular is None or n in angular:
            parts.append(f"{n} {np.degrees(v):.1f}\u00b0")
        else:
            parts.append(f"{n} {v * 1000:.0f} mm")
    return ", ".join(parts)
