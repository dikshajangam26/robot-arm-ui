"""Step 12b: move the tool to a point. This is inverse kinematics (IK): we know where the hand must be and
ask the backend for the joint angles that put it there. No Qt and no ROS in here."""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass

import numpy as np

from core.backend.base import BackendError

POINT_IK_BUDGET_S = 0.4      # per try, so an unreachable point is reported in a few seconds, not a minute
YAW_STEPS = 8


@dataclass
class GotoResult:
    success: bool
    joints: dict | None
    message: str
    pose: np.ndarray | None = None       # the 4x4 pose that was reached (tool frame in the base frame)


@contextlib.contextmanager
def _short_budget(backend, seconds: float):
    options = getattr(backend, "ik_options", None)
    if options is None:
        yield
        return
    old = options.time_budget_s
    options.time_budget_s = min(old, seconds)
    try:
        yield
    finally:
        options.time_budget_s = old


def candidate_rotations(current: np.ndarray, keep_orientation: bool) -> list[np.ndarray]:
    """Hand orientations to try. First the one the tool has now; unless it must be kept, also 'pointing down'
    at several turns around the vertical axis, because many arms cannot reach a point in their current orientation."""
    out = [np.array(current[:3, :3], dtype=float)]
    if keep_orientation:
        return out
    down = np.diag([1.0, -1.0, -1.0])
    for k in range(YAW_STEPS):
        a = 2 * math.pi * k / YAW_STEPS
        c, s = math.cos(a), math.sin(a)
        out.append(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ down)
    return out


def reach_point(backend, link: str, point, current_joints: dict, keep_orientation: bool = True) -> GotoResult:
    """Find joint values that put `link` at `point` (x, y, z in the robot base frame, metres).

    With keep_orientation the hand keeps the way it is turned now. Without it, other orientations are tried too.
    Raises BackendError when the backend itself has trouble (for example MoveIt is not answering)."""
    point = np.asarray(point, dtype=float).reshape(3)
    if not np.all(np.isfinite(point)):
        return GotoResult(False, None, "The point has to be three numbers.")
    current = backend.forward_kinematics(current_joints, link)
    best_miss = None
    with _short_budget(backend, POINT_IK_BUDGET_S):
        for rot in candidate_rotations(current, keep_orientation):
            target = np.eye(4)
            target[:3, :3] = rot
            target[:3, 3] = point
            result = backend.inverse_kinematics(target, link, seed=current_joints)
            if result.success:
                return GotoResult(True, dict(result.joints), "Found a pose that reaches the point.", target)
            miss = getattr(result, "position_error_m", None)
            if miss is not None and (best_miss is None or miss < best_miss):
                best_miss = miss
    detail = f" The closest try missed by {best_miss * 1000:.0f} mm." if best_miss is not None else ""
    hint = "The point may be out of reach, too close to the base, or blocked by a joint limit."
    if keep_orientation:
        hint += " Try switching off 'Keep tool orientation'."
    return GotoResult(False, None, f"Cannot reach that point.{detail} {hint}")
