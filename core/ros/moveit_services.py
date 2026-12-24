"""Ask a running MoveIt for forward and inverse kinematics. No Qt in here.

MoveIt's move_group node offers two services: /compute_fk (where is this link for these joint values?) and
/compute_ik (which joint values put this link here?). `RclpyMoveItServices` calls them from the app with its own
ROS connection. `FakeMoveItServices` answers with our own maths, so the window and the tests work without ROS.

Poses go in and out as a position (x, y, z in metres) and a quaternion (x, y, z, w), in the robot's base frame.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from core.ros.joint_state_link import NO_ROS_TEXT, LinkError

FK_SERVICE = "/compute_fk"
IK_SERVICE = "/compute_ik"
PLAN_SERVICE = "/plan_kinematic_path"
SCENE_SERVICE = "/apply_planning_scene"
PLAN_ATTEMPTS = 3
JOINT_TOLERANCE = 1e-3
DEFAULT_TIMEOUT_S = 1.0
NO_MOVEIT_MSGS_TEXT = ("The MoveIt message package (moveit_msgs) was not found. Install it with:  "
                       "sudo apt install ros-jazzy-moveit-msgs   and open the app again from a terminal where ROS is loaded.")

# MoveItErrorCodes values, in words a person can act on
ERROR_TEXT = {
    1: "ok",
    99999: "MoveIt failed (no more detail given).",
    -1: "MoveIt could not find a plan.",
    -2: "MoveIt made a plan that is not valid.",
    -3: "The scene changed while MoveIt was planning.",
    -6: "MoveIt ran out of time.",
    -7: "The request was cancelled.",
    -10: "The start pose is in collision.",
    -11: "The start pose breaks a path constraint.",
    -12: "The goal is in collision.",
    -13: "The goal breaks a path constraint.",
    -14: "The goal could not be reached within its tolerance.",
    -15: "MoveIt does not know the planning group. Check the group in the MoveIt panel.",
    -16: "MoveIt does not accept this goal.",
    -17: "MoveIt does not know one of the joint names or values it was sent.",
    -18: "MoveIt does not know that link name.",
    -21: "MoveIt could not convert between frames (the base frame name may differ from MoveIt's).",
    -22: "MoveIt cannot check collisions right now.",
    -23: "MoveIt's robot state is out of date.",
    -25: "MoveIt lost contact with part of the system.",
    -26: "The start pose is not valid.",
    -27: "The goal pose is not valid.",
    -31: "No inverse kinematics solution: the pose is out of reach or blocked by a joint limit.",
    -32: "MoveIt has no kinematics solver for this group.",
}
SUCCESS = 1


class ServiceError(Exception):
    """A kinematics service call failed. The message is safe to show to the user."""


def default_importer() -> SimpleNamespace:
    """Import the ROS 2 Python parts and the MoveIt message types, or raise LinkError saying what to do."""
    try:
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
    except ImportError as err:
        raise LinkError(NO_ROS_TEXT) from err
    try:
        from moveit_msgs.msg import Constraints, JointConstraint
        from moveit_msgs.srv import GetMotionPlan, GetPositionFK, GetPositionIK
    except ImportError as err:
        raise LinkError(NO_MOVEIT_MSGS_TEXT) from err
    scene = {}
    try:
        from geometry_msgs.msg import Pose
        from moveit_msgs.msg import CollisionObject, PlanningScene
        from moveit_msgs.srv import ApplyPlanningScene
        from shape_msgs.msg import SolidPrimitive
        scene = dict(ApplyPlanningScene=ApplyPlanningScene, CollisionObject=CollisionObject,
                     PlanningScene=PlanningScene, SolidPrimitive=SolidPrimitive, Pose=Pose)
    except ImportError:
        pass                    # obstacles are then reported as unavailable; everything else still works
    return SimpleNamespace(rclpy=rclpy, Context=Context, SingleThreadedExecutor=SingleThreadedExecutor,
                           GetPositionFK=GetPositionFK, GetPositionIK=GetPositionIK, GetMotionPlan=GetMotionPlan,
                           Constraints=Constraints, JointConstraint=JointConstraint, **scene)


class MoveItServices:
    """What the backend needs from MoveIt."""

    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    @property
    def ready(self) -> bool:
        raise NotImplementedError

    def set_model(self, model) -> None:
        """Lets a fake know which robot to use. The real services do not need it."""

    def compute_fk(self, joints: dict, base_frame: str, link: str) -> tuple[list, list]:
        """(position, quaternion) of `link` in `base_frame`. Raises ServiceError."""
        raise NotImplementedError

    def compute_ik(self, group: str, base_frame: str, link: str, position, quaternion, seed: dict,
                   timeout_s: float = DEFAULT_TIMEOUT_S) -> tuple[bool, dict, str]:
        """(found, joint values, message). Joint values may hold more joints than the group. Raises ServiceError."""
        raise NotImplementedError

    def plan(self, group: str, start: dict, goal: dict, planning_time_s: float = 5.0,
             velocity_scale: float = 0.5, acceleration_scale: float = 0.5) -> tuple[bool, list, list, list, str]:
        """Plan from `start` to the joint values in `goal`.

        Returns (found, joint names, times in seconds, positions per time, message). Raises ServiceError."""
        raise NotImplementedError

    def apply_scene(self, frame: str, add: list, remove: list) -> None:
        """Add (or replace) the obstacles in `add` (core.scene.Obstacle, positions in `frame`) and delete the
        obstacle names in `remove` from MoveIt's planning scene. Raises ServiceError."""
        raise NotImplementedError


class RclpyMoveItServices(MoveItServices):
    """Calls /compute_fk and /compute_ik with its own ROS context, so it never disturbs anything else."""

    def __init__(self, importer=default_importer, timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        self._importer = importer
        self.timeout_s = timeout_s
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._ros = None
        self._context = self._node = self._executor = self._fk = self._ik = self._plan = self._scene = None

    def start(self) -> None:
        if self._thread is not None:
            return
        ros = self._importer()
        try:
            context = ros.Context()
            ros.rclpy.init(context=context)
            node = ros.rclpy.create_node("robot_arm_ui_moveit_services", context=context)
            fk = node.create_client(ros.GetPositionFK, FK_SERVICE)
            ik = node.create_client(ros.GetPositionIK, IK_SERVICE)
            plan = node.create_client(ros.GetMotionPlan, PLAN_SERVICE)
            scene = node.create_client(ros.ApplyPlanningScene, SCENE_SERVICE) if hasattr(ros, "ApplyPlanningScene") else None
            executor = ros.SingleThreadedExecutor(context=context)
            executor.add_node(node)
        except Exception as err:   # rclpy raises many kinds of errors here
            raise LinkError(f"Could not connect to ROS 2: {err}") from err
        self._ros, self._context, self._node, self._executor, self._fk, self._ik = ros, context, node, executor, fk, ik
        self._plan = plan
        self._scene = scene
        self._stop.clear()
        self._thread = threading.Thread(target=self._spin, name="moveit-services", daemon=True)
        self._thread.start()

    def _spin(self) -> None:
        while not self._stop.is_set():
            try:
                self._executor.spin_once(timeout_sec=0.1)
            except Exception:
                if self._stop.is_set():
                    break
                time.sleep(0.1)

    @property
    def ready(self) -> bool:
        if self._thread is None:
            return False
        try:
            return bool(self._fk.service_is_ready() and self._ik.service_is_ready())
        except Exception:
            return False

    def _need_started(self) -> None:
        if self._thread is None:
            raise ServiceError("MoveIt is not connected.")

    def _call(self, client, request, what: str, timeout_s: float | None = None):
        self._need_started()
        timeout_s = self.timeout_s if timeout_s is None else timeout_s
        done = threading.Event()
        try:
            future = client.call_async(request)
            future.add_done_callback(lambda _f: done.set())
        except Exception as err:
            raise ServiceError(f"Could not ask MoveIt for {what}: {err}") from err
        if not done.wait(timeout_s):
            try:
                client.remove_pending_request(future)
            except Exception:
                pass
            raise ServiceError(f"MoveIt did not answer ({what}) within {timeout_s:g} s. Is it still running?")
        try:
            return future.result()
        except Exception as err:
            raise ServiceError(f"MoveIt could not answer ({what}): {err}") from err

    @staticmethod
    def _fill_state(state, joints: dict) -> None:
        state.joint_state.name = list(joints)
        state.joint_state.position = [float(v) for v in joints.values()]

    def compute_fk(self, joints: dict, base_frame: str, link: str) -> tuple[list, list]:
        self._need_started()
        request = self._ros.GetPositionFK.Request()
        request.header.frame_id = base_frame
        request.fk_link_names = [link]
        self._fill_state(request.robot_state, joints)
        response = self._call(self._fk, request, "forward kinematics")
        if response.error_code.val != SUCCESS:
            raise ServiceError(ERROR_TEXT.get(response.error_code.val, f"MoveIt error {response.error_code.val}."))
        if not response.pose_stamped:
            raise ServiceError("MoveIt returned no pose.")
        p = response.pose_stamped[0].pose
        return ([p.position.x, p.position.y, p.position.z],
                [p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w])

    def compute_ik(self, group, base_frame, link, position, quaternion, seed, timeout_s=DEFAULT_TIMEOUT_S):
        self._need_started()
        request = self._ros.GetPositionIK.Request()
        ik = request.ik_request
        ik.group_name = group
        ik.ik_link_name = link
        ik.avoid_collisions = False
        ik.timeout.sec = int(timeout_s)
        ik.timeout.nanosec = int((timeout_s - int(timeout_s)) * 1e9)
        self._fill_state(ik.robot_state, seed)
        ik.pose_stamped.header.frame_id = base_frame
        pose = ik.pose_stamped.pose
        pose.position.x, pose.position.y, pose.position.z = (float(v) for v in position)
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = (float(v) for v in quaternion)
        response = self._call(self._ik, request, "inverse kinematics", max(self.timeout_s, timeout_s + 0.5))
        code = response.error_code.val
        if code != SUCCESS:
            return False, {}, ERROR_TEXT.get(code, f"MoveIt error {code}.")
        state = response.solution.joint_state
        return True, {n: float(v) for n, v in zip(state.name, state.position)}, "ok"

    def plan(self, group, start, goal, planning_time_s=5.0, velocity_scale=0.5, acceleration_scale=0.5):
        self._need_started()
        request = self._ros.GetMotionPlan.Request()
        mpr = request.motion_plan_request
        mpr.group_name = group
        self._fill_state(mpr.start_state, start)
        mpr.start_state.is_diff = False
        constraints = self._ros.Constraints()
        for name, value in goal.items():
            c = self._ros.JointConstraint()
            c.joint_name = name
            c.position = float(value)
            c.tolerance_above = c.tolerance_below = JOINT_TOLERANCE
            c.weight = 1.0
            constraints.joint_constraints.append(c)
        mpr.goal_constraints = [constraints]
        mpr.num_planning_attempts = PLAN_ATTEMPTS
        mpr.allowed_planning_time = float(planning_time_s)
        mpr.max_velocity_scaling_factor = float(velocity_scale)
        mpr.max_acceleration_scaling_factor = float(acceleration_scale)
        response = self._call(self._plan, request, "a motion plan", planning_time_s * PLAN_ATTEMPTS + 2.0)
        reply = response.motion_plan_response
        if reply.error_code.val != SUCCESS:
            return False, [], [], [], ERROR_TEXT.get(reply.error_code.val, f"MoveIt error {reply.error_code.val}.")
        path = reply.trajectory.joint_trajectory
        times = [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in path.points]
        positions = [[float(v) for v in p.positions] for p in path.points]
        if not positions:
            return False, [], [], [], "MoveIt returned an empty plan."
        return True, list(path.joint_names), times, positions, "ok"

    def apply_scene(self, frame, add, remove):
        self._need_started()
        if self._scene is None:
            raise ServiceError("This ROS install cannot change MoveIt's planning scene (moveit_msgs ApplyPlanningScene "
                               "or shape_msgs is missing).")
        ros = self._ros
        request = ros.ApplyPlanningScene.Request()
        scene = ros.PlanningScene()
        scene.is_diff = True
        objects = []
        for ob in add:
            co = ros.CollisionObject()
            co.id = ob.name
            co.header.frame_id = frame
            kind, dims = ob.primitive()
            prim = ros.SolidPrimitive()
            prim.type = kind
            prim.dimensions = [float(d) for d in dims]
            pose = ros.Pose()
            pose.position.x, pose.position.y, pose.position.z = ob.position
            pose.orientation.w = 1.0
            co.primitives = [prim]
            co.primitive_poses = [pose]
            co.operation = co.ADD
            objects.append(co)
        for name in remove:
            co = ros.CollisionObject()
            co.id = name
            co.header.frame_id = frame
            co.operation = co.REMOVE
            objects.append(co)
        scene.world.collision_objects = objects
        request.scene = scene
        response = self._call(self._scene, request, "a planning scene change", 3.0)
        if not response.success:
            raise ServiceError("MoveIt did not accept the planning scene change.")

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=2.0)
        for step in (lambda: self._executor.shutdown(), lambda: self._node.destroy_node(),
                     lambda: self._context.try_shutdown()):
            try:
                step()
            except Exception:
                pass
        self._thread = None


class FakeMoveItServices(MoveItServices):
    """Answers with our own kinematics. For the tests, and for trying the app without ROS."""

    def __init__(self, ready: bool = True) -> None:
        self._ready = ready
        self.started = self.stopped = False
        self.model = None
        self.calls: list[tuple] = []
        self.fail_with: str | None = None      # set to a message to make every call fail
        self.scene: dict = {}                  # obstacles by name, as MoveIt would hold them

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    @property
    def ready(self) -> bool:
        return self._ready and self.started and not self.stopped

    def set_model(self, model) -> None:
        self.model = model

    def compute_fk(self, joints, base_frame, link):
        from scipy.spatial.transform import Rotation
        self.calls.append(("fk", dict(joints), base_frame, link))
        if self.fail_with:
            raise ServiceError(self.fail_with)
        pose = self.model.link_transforms(joints)[link]
        return list(pose[:3, 3]), list(Rotation.from_matrix(pose[:3, :3]).as_quat())

    def compute_ik(self, group, base_frame, link, position, quaternion, seed, timeout_s=DEFAULT_TIMEOUT_S):
        import numpy as np
        from scipy.spatial.transform import Rotation
        from core.kinematics.local import solve_ik
        self.calls.append(("ik", group, base_frame, link, list(position), list(quaternion), dict(seed)))
        if self.fail_with:
            raise ServiceError(self.fail_with)
        target = np.eye(4)
        target[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
        target[:3, 3] = position
        result = solve_ik(self.model, target, link, seed)
        if not result.success:
            return False, {}, ERROR_TEXT[-31]
        return True, dict(result.joints), "ok"

    def apply_scene(self, frame, add, remove):
        self.calls.append(("scene", frame, [o.name for o in add], list(remove)))
        if self.fail_with:
            raise ServiceError(self.fail_with)
        for name in remove:
            self.scene.pop(name, None)
        for ob in add:
            self.scene[ob.name] = ob

    def plan(self, group, start, goal, planning_time_s=5.0, velocity_scale=0.5, acceleration_scale=0.5):
        from core.backend.local import LocalBackend
        self.calls.append(("plan", group, dict(start), dict(goal), planning_time_s, velocity_scale, acceleration_scale))
        if self.fail_with:
            raise ServiceError(self.fail_with)
        local = LocalBackend()
        local.set_robot(self.model)
        result = local.plan_to_joints(start, goal)
        if not result.success:
            return False, [], [], [], ERROR_TEXT[-1]
        t = result.trajectory
        return True, list(t.joint_names), [float(x) for x in t.times], [list(map(float, row)) for row in t.positions], "ok"
