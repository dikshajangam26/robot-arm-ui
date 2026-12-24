"""The MoveIt 2 backend: forward and inverse kinematics are answered by a running MoveIt (Step 11).

Planning through MoveIt comes in Steps 12 to 14. Until MoveIt is running and has been connected with
`connect()`, this backend is switched off (`available` is False) and the window keeps using the Local one.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from core.backend.base import BackendError, IKResult, PlanResult, RobotBackend, Trajectory
from core.ros.moveit_services import MoveItServices, RclpyMoveItServices, ServiceError

NOT_CONNECTED = "MoveIt is not connected. Start MoveIt in the MoveIt panel first."
NO_GROUP = "No planning group chosen for this robot. Check the MoveIt panel and its configuration."


class MoveItBackend(RobotBackend):
    name = "MoveIt"

    def __init__(self, services_factory=RclpyMoveItServices) -> None:
        self._factory = services_factory
        self.services: MoveItServices | None = None
        self.model = None
        self.group: str | None = None      # the MoveIt planning group that moves this robot
        self.group_joints: set | None = None    # the joints of that group (None: use every movable joint)
        self.planning_time_s = 5.0
        self.velocity_scale = 0.5
        self.acceleration_scale = 0.5
        self._scene_names: set = set()     # the obstacles we have put into MoveIt's planning scene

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
        self._scene_names = set()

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
            self.group = self.group_joints = None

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

    # ---- obstacles (Step 15) ---------------------------------------------------------
    def sync_scene(self, obstacles: list) -> int:
        """Make MoveIt's planning scene hold exactly these obstacles (ours only; others are left alone).
        Returns how many obstacles are there now. Raises BackendError."""
        services, model = self._need_ready()
        wanted = {o.name for o in obstacles}
        removed = sorted(self._scene_names - wanted)
        try:
            services.apply_scene(model.base_link, list(obstacles), removed)
        except ServiceError as err:
            raise BackendError(str(err)) from err
        self._scene_names = wanted
        return len(wanted)

    def forget_scene(self) -> None:
        """Call when MoveIt was restarted: its scene is empty again."""
        self._scene_names = set()

    # ---- planning (Step 12) ---------------------------------------------------------
    def plan_to_joints(self, start: dict, goal: dict) -> PlanResult:
        """Ask MoveIt (OMPL) for a collision-free motion. It is only planned, never executed."""
        services, model = self._need_ready()
        if not self.group:
            raise BackendError(NO_GROUP)
        names = {j.name for j in model.movable_joints}
        wanted = self.group_joints if self.group_joints else names
        full_start = {n: float(start.get(n, 0.0)) for n in names}
        goal_joints = {n: float(v) for n, v in goal.items() if n in wanted}
        try:
            found, joint_names, times, positions, message = services.plan(
                self.group, full_start, goal_joints, self.planning_time_s, self.velocity_scale, self.acceleration_scale)
        except ServiceError as err:
            raise BackendError(str(err)) from err
        if not found:
            return PlanResult(False, None, message)
        trajectory = Trajectory(joint_names, np.array(times, float), np.array(positions, float).reshape(len(times), -1))
        return PlanResult(True, trajectory, f"Planned by MoveIt: {len(times)} points over {trajectory.duration:.2f} s "
                                            f"(group {self.group}).")

    def plan_to_pose(self, start: dict, target: np.ndarray, link: str) -> PlanResult:
        result = self.inverse_kinematics(target, link, seed=start)
        if not result.success:
            return PlanResult(False, None, result.message)
        return self.plan_to_joints(start, result.joints)
