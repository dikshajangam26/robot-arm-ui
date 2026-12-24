"""Step 13: a movement through several waypoints. No Qt and no ROS in here.

Two ways to join the points: JOINT segments (each leg is planned by the backend, joints move in a smooth line) and
STRAIGHT segments (the tool follows a straight line in space; every step is solved with inverse kinematics)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from core.backend.base import BackendError, PlanResult, Trajectory

STEP_M = 0.02                 # distance between solved points along a straight leg
MAX_STEPS_PER_LEG = 60
MAX_JUMP_RAD = 0.8            # a bigger jump of one joint between two steps means the arm would flip: refuse
MIN_STEP_TIME_S = 0.04
SPEED_FRACTION = 0.5          # straight legs run at half the joint speed limit
DEFAULT_SPEED = 1.0


class PathError(ValueError):
    pass


@dataclass
class Waypoint:
    name: str
    joints: dict

    def to_dict(self) -> dict:
        return {"name": self.name, "joints": {k: float(v) for k, v in self.joints.items()}}

    @staticmethod
    def from_dict(d: dict) -> "Waypoint":
        try:
            joints = {str(k): float(v) for k, v in dict(d["joints"]).items()}
            if not joints or not all(math.isfinite(v) for v in joints.values()):
                raise PathError("a waypoint has no usable joint values")
            return Waypoint(str(d["name"]), joints)
        except (KeyError, TypeError, ValueError) as err:
            raise PathError(f"A waypoint in the file is incomplete ({err}).") from err


def join_trajectories(parts: list[Trajectory]) -> Trajectory:
    """Put trajectories one after the other (the end of one is the start of the next)."""
    names = parts[0].joint_names
    times, rows, offset = [], [], 0.0
    for k, t in enumerate(parts):
        if list(t.joint_names) != list(names):
            raise PathError("The parts of the path use different joints.")
        start = 1 if k else 0                 # drop the duplicated first point
        times.extend(float(x) + offset for x in t.times[start:])
        rows.extend(list(r) for r in t.positions[start:])
        offset += float(t.times[-1])
    return Trajectory(list(names), np.array(times, float), np.array(rows, float))


def time_parameterize(names: list, rows: list, speeds: list) -> Trajectory:
    """Give each step the time its fastest joint needs, so the arm never exceeds SPEED_FRACTION of its speed limit."""
    q = np.array(rows, float)
    sp = np.maximum(np.array(speeds, float) * SPEED_FRACTION, 1e-6)
    times = [0.0]
    for a, b in zip(q[:-1], q[1:]):
        times.append(times[-1] + max(MIN_STEP_TIME_S, float(np.max(np.abs(b - a) / sp))))
    return Trajectory(list(names), np.array(times, float), q)


def _joint_speeds(model) -> tuple[list, list]:
    names = [j.name for j in model.movable_joints]
    return names, [j.velocity if j.velocity else DEFAULT_SPEED for j in model.movable_joints]


def _differs(a: dict, b: dict) -> bool:
    return any(abs(a.get(n, 0.0) - b.get(n, 0.0)) > 1e-6 for n in set(a) | set(b))


def plan_joint_path(backend, waypoints: list, loop: bool = False) -> PlanResult:
    """Plan each leg with the backend (Local or MoveIt) and join the legs."""
    if len(waypoints) < 2:
        return PlanResult(False, None, "Add at least two waypoints.")
    stops = list(waypoints) + ([waypoints[0]] if loop else [])
    parts = []
    for a, b in zip(stops[:-1], stops[1:]):
        if not _differs(a.joints, b.joints):
            continue
        result = backend.plan_to_joints(a.joints, b.joints)
        if not result.success:
            return PlanResult(False, None, f"Leg '{a.name}' to '{b.name}': {result.message}")
        parts.append(result.trajectory)
    if not parts:
        return PlanResult(False, None, "All the waypoints are the same pose.")
    t = join_trajectories(parts)
    return PlanResult(True, t, f"Joint path through {len(waypoints)} waypoints{' (loop)' if loop else ''}: "
                               f"{len(t.times)} points over {t.duration:.2f} s.")


def plan_straight_path(backend, model, link: str, waypoints: list, loop: bool = False) -> PlanResult:
    """The tool moves in a straight line between waypoints (its turning is blended smoothly)."""
    if len(waypoints) < 2:
        return PlanResult(False, None, "Add at least two waypoints.")
    names, speeds = _joint_speeds(model)
    stops = list(waypoints) + ([waypoints[0]] if loop else [])
    poses = [backend.forward_kinematics(w.joints, link) for w in stops]
    rows = [[stops[0].joints.get(n, 0.0) for n in names]]
    seed = {n: v for n, v in zip(names, rows[0])}
    for k in range(len(stops) - 1):
        p0, p1 = poses[k], poses[k + 1]
        dist = float(np.linalg.norm(p1[:3, 3] - p0[:3, 3]))
        turn = float((Rotation.from_matrix(p0[:3, :3]).inv() * Rotation.from_matrix(p1[:3, :3])).magnitude())
        if dist < 1e-6 and turn < 1e-4:
            continue
        steps = int(min(MAX_STEPS_PER_LEG, max(2, math.ceil(max(dist / STEP_M, turn / 0.2)))))
        slerp = Slerp([0.0, 1.0], Rotation.from_matrix([p0[:3, :3], p1[:3, :3]]))
        for i in range(1, steps + 1):
            f = i / steps
            target = np.eye(4)
            target[:3, :3] = slerp([f]).as_matrix()[0]
            target[:3, 3] = (1 - f) * p0[:3, 3] + f * p1[:3, 3]
            res = backend.inverse_kinematics(target, link, seed=seed)
            if not res.success:
                return PlanResult(False, None, f"Straight line '{stops[k].name}' to '{stops[k + 1].name}' fails "
                                               f"{f * 100:.0f}% of the way: {res.message} Try 'Joint' legs instead.")
            row = [res.joints.get(n, seed.get(n, 0.0)) for n in names]
            if np.max(np.abs(np.array(row) - np.array(rows[-1]))) > MAX_JUMP_RAD:
                return PlanResult(False, None, f"Straight line '{stops[k].name}' to '{stops[k + 1].name}' would make "
                                               f"a joint flip {f * 100:.0f}% of the way. Try 'Joint' legs instead.")
            rows.append(row)
            seed = {n: v for n, v in zip(names, row)}
    if len(rows) < 2:
        return PlanResult(False, None, "All the waypoints are the same pose.")
    t = time_parameterize(names, rows, speeds)
    return PlanResult(True, t, f"Straight-line path through {len(waypoints)} waypoints{' (loop)' if loop else ''}: "
                               f"{len(t.times)} points over {t.duration:.2f} s.")


def plan_path(backend, model, link: str, waypoints: list, loop: bool = False, straight: bool = False) -> PlanResult:
    try:
        if straight:
            return plan_straight_path(backend, model, link, waypoints, loop)
        return plan_joint_path(backend, waypoints, loop)
    except BackendError as err:
        return PlanResult(False, None, str(err))
