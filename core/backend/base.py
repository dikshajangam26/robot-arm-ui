"""The one interface the UI talks to for pose, inverse kinematics and planning.

Two versions exist: LocalBackend (our own maths, no ROS needed) and MoveItBackend (ROS 2, later).
The UI only ever calls the methods below, so it does not care which one is behind them.
Joint values are always a dict {joint name: value}, in radians (or metres for sliding joints).
Poses are 4x4 matrices in the robot's base frame, in metres.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class BackendError(Exception):
    """The backend cannot do this right now. The message is safe to show to the user."""


@dataclass
class IKResult:
    success: bool
    joints: dict | None      # the answer (or the closest try when success is False)
    message: str
    position_error_m: float = 0.0
    rotation_error_rad: float = 0.0


@dataclass
class Trajectory:
    joint_names: list
    times: np.ndarray        # shape (N,), seconds, starts at 0
    positions: np.ndarray    # shape (N, number of joints)

    @property
    def duration(self) -> float:
        return float(self.times[-1])

    def point(self, i: int) -> dict:
        return {n: float(v) for n, v in zip(self.joint_names, self.positions[i])}


@dataclass
class PlanResult:
    success: bool
    trajectory: Trajectory | None
    message: str


class RobotBackend(ABC):
    name = "?"

    @property
    @abstractmethod
    def available(self) -> bool:
        """True when this backend can be used right now."""

    @property
    @abstractmethod
    def status_text(self) -> str:
        """One short line for the status bar."""

    @abstractmethod
    def set_robot(self, model) -> None:
        """Tell the backend which robot is loaded (a RobotModel)."""

    @abstractmethod
    def forward_kinematics(self, joints: dict, link: str) -> np.ndarray:
        """4x4 pose of `link` for the given joint values."""

    @abstractmethod
    def inverse_kinematics(self, target: np.ndarray, link: str, seed: dict | None = None) -> IKResult:
        """Joint values that put `link` at the 4x4 `target` pose."""

    @abstractmethod
    def plan_to_joints(self, start: dict, goal: dict) -> PlanResult:
        """A motion from one set of joint values to another."""

    @abstractmethod
    def plan_to_pose(self, start: dict, target: np.ndarray, link: str) -> PlanResult:
        """A motion that ends with `link` at the 4x4 `target` pose."""
