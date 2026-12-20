"""The MoveIt 2 backend. For now this is a placeholder: it is switched off until the ROS link exists."""
from __future__ import annotations

from core.backend.base import BackendError, RobotBackend

NOT_CONNECTED = "MoveIt is not connected yet. The ROS connection is built in a later step."


class MoveItBackend(RobotBackend):
    name = "MoveIt"

    @property
    def available(self) -> bool:
        return False

    @property
    def status_text(self) -> str:
        return "MoveIt (not connected)"

    def set_robot(self, model) -> None:
        pass

    def forward_kinematics(self, joints, link):
        raise BackendError(NOT_CONNECTED)

    def inverse_kinematics(self, target, link, seed=None):
        raise BackendError(NOT_CONNECTED)

    def plan_to_joints(self, start, goal):
        raise BackendError(NOT_CONNECTED)

    def plan_to_pose(self, start, target, link):
        raise BackendError(NOT_CONNECTED)
