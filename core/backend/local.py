"""The built-in backend: our own maths, no ROS needed."""
from __future__ import annotations

import math

import numpy as np

from core.backend.base import BackendError, IKResult, PlanResult, RobotBackend, Trajectory
from core.kinematics.local import IKOptions, solve_ik

DEFAULT_MAX_SPEED = 1.0   # rad/s (or m/s) when the robot file gives no speed limit
SAMPLE_PERIOD_S = 0.05
MIN_DURATION_S = 0.5


class LocalBackend(RobotBackend):
    name = "Local"

    def __init__(self, ik_options: IKOptions | None = None):
        self.model = None
        self.ik_options = ik_options or IKOptions()

    @property
    def available(self) -> bool:
        return True

    @property
    def status_text(self) -> str:
        return "Local (built-in maths, no ROS)"

    def set_robot(self, model) -> None:
        self.model = model

    def _need_robot(self):
        if self.model is None:
            raise BackendError("No robot is loaded.")
        return self.model

    def forward_kinematics(self, joints: dict, link: str) -> np.ndarray:
        model = self._need_robot()
        if link not in model.links:
            raise BackendError(f"The robot has no link called '{link}'.")
        return model.link_transforms(joints)[link]

    def inverse_kinematics(self, target, link: str, seed: dict | None = None) -> IKResult:
        model = self._need_robot()
        if link not in model.links:
            raise BackendError(f"The robot has no link called '{link}'.")
        return solve_ik(model, target, link, seed, self.ik_options)

    def plan_to_joints(self, start: dict, goal: dict) -> PlanResult:
        """A straight line in joint space with a smooth start and stop. It does NOT check for collisions."""
        model = self._need_robot()
        joints = model.movable_joints
        names = [j.name for j in joints]
        q0 = np.array([start.get(n, 0.0) for n in names])
        q1 = np.array([goal.get(n, 0.0) for n in names])
        for j, a, b in zip(joints, q0, q1):
            lo = -math.pi if j.lower is None else j.lower
            hi = math.pi if j.upper is None else j.upper
            if not (lo - 1e-9 <= b <= hi + 1e-9):
                return PlanResult(False, None, f"The goal for '{j.name}' is outside its limits ({lo:.3f} to {hi:.3f}).")
            if not (lo - 1e-9 <= a <= hi + 1e-9):
                return PlanResult(False, None, f"The start value of '{j.name}' is outside its limits ({lo:.3f} to {hi:.3f}).")
        speeds = np.array([j.velocity if j.velocity else DEFAULT_MAX_SPEED for j in joints])
        # the smooth profile 3s^2 - 2s^3 peaks at 1.5 times the average speed
        duration = max(MIN_DURATION_S, float(np.max(1.5 * np.abs(q1 - q0) / speeds)))
        times = np.arange(0.0, duration, SAMPLE_PERIOD_S)
        times = np.append(times, duration)
        s = times / duration
        blend = 3 * s ** 2 - 2 * s ** 3
        positions = q0 + np.outer(blend, q1 - q0)
        return PlanResult(True, Trajectory(names, times, positions),
                          f"Planned {len(times)} points over {duration:.2f} s (not checked for collisions).")

    def plan_to_pose(self, start: dict, target, link: str) -> PlanResult:
        result = self.inverse_kinematics(target, link, seed=start)
        if not result.success:
            return PlanResult(False, None, result.message)
        return self.plan_to_joints(start, result.joints)
