"""The MoveIt 2 backend: forward and inverse kinematics are answered by a running MoveIt (Step 11).

Planning through MoveIt comes in Steps 12 to 14. Until MoveIt is running and has been connected with
`connect()`, this backend is switched off (`available` is False) and the window keeps using the Local one.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from core.backend.base import BackendError, IKResult, RobotBackend
from core.ros.moveit_services import MoveItServices, RclpyMoveItServices, ServiceError

NOT_CONNECTED = "MoveIt is not connected. Start MoveIt in the MoveIt panel first."
NO_GROUP = "No planning group chosen for this robot. Check the MoveIt panel and its configuration."
PLANNING_LATER = "Planning through MoveIt comes in a later step (12 to 14)."


class MoveItBackend(RobotBackend):
    name = "MoveIt"

    def __init__(self, services_factory=RclpyMoveItServices) -> None:
        self._factory = services_factory
        self.services: MoveItServices | None = None
        self.model = None
        self.group: str | None = None      # the MoveIt planning group that moves this robot

    # ---- connecting ------------------------------------------------------------
    def connect(self) -> None:
        """Open the ROS connection. Raises LinkError (a readable message) if ROS or moveit_msgs is missing."""
        if self.services is None:
            self.services = self._factory()
            self.services.set_model(self.model)
            try:
                self.services.start()
            except Exception:
                self.services = None
                raise

    def disconnect(self) -> None:
        if self.services is not None:
            self.services.stop()
            self.services = None

    @property
    def available(self) -> bool:
        return self.services is not None and self.model is not None and self.services.ready

    @property
    def status_text(self) -> str:
        if self.available:
            return f"MoveIt (group: {self.group})" if self.group else "MoveIt (no group chosen)"
        if self.services is not None:
            return "MoveIt (waiting for the move_group services)"
        return "MoveIt (not connected)"

    def set_robot(self, model) -> None:
        self.model = model
        if self.services is not None:
            self.services.set_model(model)
        if model is None:
            self.group = None

    # ---- kinematics ---------------------------------------------------------------
    def _need_ready(self):
        if self.services is None or self.model is None:
            raise BackendError(NOT_CONNECTED)
        return self.services, self.model

    def forward_kinematics(self, joints: dict, link: str) -> np.ndarray:
        services, model = self._need_ready()
        try:
            position, quat = services.compute_fk(joints, model.base_link, link)
        except ServiceError as err:
            raise BackendError(str(err)) from err
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(quat).as_matrix()
        pose[:3, 3] = position
        return pose

    def inverse_kinematics(self, target: np.ndarray, link: str, seed: dict | None = None) -> IKResult:
        services, model = self._need_ready()
        if not self.group:
            raise BackendError(NO_GROUP)
        start = {j.name: 0.0 for j in model.movable_joints}
        start.update(seed or {})
        quat = Rotation.from_matrix(np.asarray(target)[:3, :3]).as_quat()
        try:
            found, solution, message = services.compute_ik(self.group, model.base_link, link,
                                                           list(np.asarray(target)[:3, 3]), list(quat), start)
        except ServiceError as err:
            raise BackendError(str(err)) from err
        if not found:
            return IKResult(False, None, message)
        # MoveIt may send back joints that are not ours (or fewer than ours): keep ours, fill the rest from the start
        joints = dict(start)
        joints.update({n: v for n, v in solution.items() if n in start})
        return IKResult(True, joints, f"Solved by MoveIt (group {self.group}).")

    # ---- planning (later steps) -----------------------------------------------------
    def plan_to_joints(self, start, goal):
        raise BackendError(PLANNING_LATER)

    def plan_to_pose(self, start, target, link):
        raise BackendError(PLANNING_LATER)
