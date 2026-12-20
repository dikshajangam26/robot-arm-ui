"""Our own kinematics maths: the geometric Jacobian and a damped-least-squares inverse kinematics solver.

This is a first working version so the UI is useful without ROS. The kinematics person's own
versions can replace it later without the UI changing (see core/backend).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:  # imported only for type hints: core.backend imports this module, so a real import would loop
    from core.backend.base import IKResult



def chain_joint_names(model, link: str) -> list[str]:
    """Names of the joints between the base and `link`, base first."""
    by_child = {j.child: j for j in model.joints}
    names = []
    while link in by_child:
        joint = by_child[link]
        names.append(joint.name)
        link = joint.parent
    return names[::-1]


def geometric_jacobian(model, joints: dict, link: str) -> np.ndarray:
    """6 x n matrix: how fast the tool moves (3 rows) and turns (3 rows) per unit speed of each movable joint."""
    transforms = model.link_transforms(joints)
    tool_pos = transforms[link][:3, 3]
    on_chain = set(chain_joint_names(model, link))
    columns = []
    for joint in model.movable_joints:
        col = np.zeros(6)
        if joint.name in on_chain:
            frame = transforms[joint.child]
            axis = np.asarray(joint.axis, dtype=float)
            axis = frame[:3, :3] @ (axis / np.linalg.norm(axis))
            if joint.type == "prismatic":
                col[:3] = axis
            else:
                col[:3] = np.cross(axis, tool_pos - frame[:3, 3])
                col[3:] = axis
        columns.append(col)
    return np.array(columns).T


def pose_error(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    """6-vector: position difference (m) then the turn needed (rotation vector, rad), both in the base frame."""
    rot = Rotation.from_matrix(target[:3, :3] @ current[:3, :3].T).as_rotvec()
    return np.concatenate([target[:3, 3] - current[:3, 3], rot])


@dataclass
class IKOptions:
    max_iterations: int = 200
    position_tolerance_m: float = 1e-5
    rotation_tolerance_rad: float = 1e-4
    damping: float = 0.05        # larger = steadier near singular poses, slower to converge
    max_step_rad: float = 0.3    # biggest change of any joint in one iteration
    restarts: int = 12           # extra tries from random starting poses
    stall_iterations: int = 15   # give up a try when the error has not improved for this many iterations
    time_budget_s: float = 1.0   # never think longer than this


def _limits(model):
    lo, hi = [], []
    for j in model.movable_joints:
        lo.append(-math.pi if j.lower is None else j.lower)
        hi.append(math.pi if j.upper is None else j.upper)
    return np.array(lo), np.array(hi)


def solve_ik(model, target: np.ndarray, link: str, seed: dict | None = None,
             options: IKOptions | None = None, rng=None) -> IKResult:
    opt = options or IKOptions()
    rng = rng or np.random.default_rng(0)  # same answer every run
    names = [j.name for j in model.movable_joints]
    from core.backend.base import IKResult

    lo, hi = _limits(model)
    start = np.clip(np.array([(seed or {}).get(n, 0.0) for n in names]), lo, hi)
    target = np.asarray(target, dtype=float)

    best_q, best_err = start.copy(), None
    deadline = time.monotonic() + opt.time_budget_s
    for attempt in range(opt.restarts + 1):
        if attempt > 0 and time.monotonic() > deadline:
            break
        q = start.copy() if attempt == 0 else rng.uniform(lo, hi)
        try_best, since_better = None, 0
        for _ in range(opt.max_iterations):
            cfg = dict(zip(names, q))
            err = pose_error(target, model.link_transforms(cfg)[link])
            pos_err, rot_err = np.linalg.norm(err[:3]), np.linalg.norm(err[3:])
            score = pos_err + rot_err
            if best_err is None or score < best_err[0]:
                best_q, best_err = q.copy(), (score, pos_err, rot_err)
            if pos_err < opt.position_tolerance_m and rot_err < opt.rotation_tolerance_rad:
                return IKResult(True, dict(zip(names, q)), "Found a solution.", float(pos_err), float(rot_err))
            if try_best is None or score < try_best * 0.99:   # needs to improve by at least 1 percent
                try_best, since_better = score, 0
            else:
                since_better += 1
                if since_better >= opt.stall_iterations or time.monotonic() > deadline:
                    break
            jac = geometric_jacobian(model, cfg, link)
            damping = max(1e-3, opt.damping * min(1.0, score / 0.05))   # less damping as we close in: faster finish
            dq = jac.T @ np.linalg.solve(jac @ jac.T + damping ** 2 * np.eye(6), err)
            biggest = np.max(np.abs(dq))
            if biggest > opt.max_step_rad:
                dq *= opt.max_step_rad / biggest
            new_q = np.clip(q + dq, lo, hi)
            if np.max(np.abs(new_q - q)) < 1e-9:  # stuck (out of reach or against the limits): give up this try
                break
            q = new_q
    _, pos_err, rot_err = best_err
    return IKResult(
        False, dict(zip(names, best_q)),
        f"No solution found. The closest try is {pos_err * 1000:.1f} mm and {math.degrees(rot_err):.1f} degrees away. "
        "The target may be out of reach or blocked by the joint limits.",
        float(pos_err), float(rot_err))
