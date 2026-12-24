"""Step 14: run a planned trajectory on the (simulated) robot through its FollowJointTrajectory controller.

The window never waits for the robot: `execute()` returns at once and `status()` is polled by a timer.
Only the demo.launch.py simulated robot has been tried; a real robot needs its own safety checks first.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace

from core.ros.joint_state_link import NO_ROS_TEXT, LinkError

IDLE, SENDING, RUNNING, SUCCEEDED, FAILED, CANCELED = "idle", "sending", "running", "succeeded", "failed", "canceled"
FINISHED = (SUCCEEDED, FAILED, CANCELED)
ACTION_TYPE = "control_msgs/action/FollowJointTrajectory"
START_DELAY_S = 0.5        # the first point is this far in the future, so the controller blends from where the arm is
NO_CONTROL_MSGS_TEXT = ("The ROS control message package (control_msgs) was not found. Install it with:  "
                        "sudo apt install ros-jazzy-control-msgs   and open the app again from a terminal where ROS is loaded.")
NO_CONTROLLER_TEXT = ("No FollowJointTrajectory controller found. Start MoveIt with its simulated robot "
                      "(demo.launch.py) in the MoveIt panel and wait for 'Running - ready to plan'.")
GOAL_ERRORS = {
    -1: "The trajectory is not valid for this controller.",
    -2: "The controller does not know one of the joint names.",
    -3: "The robot was not at the start of the movement (it is too far from the first point).",
    -4: "The robot drifted off the planned path.",
    -5: "The robot did not reach the goal in time.",
}


class ExecError(Exception):
    pass


@dataclass
class ExecStatus:
    state: str = IDLE
    message: str = ""
    progress: float = 0.0          # 0 to 1

    @property
    def finished(self) -> bool:
        return self.state in FINISHED

    @property
    def busy(self) -> bool:
        return self.state in (SENDING, RUNNING)


def default_importer() -> SimpleNamespace:
    try:
        import rclpy
        from rclpy.action import ActionClient, get_action_names_and_types
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
    except ImportError as err:
        raise LinkError(NO_ROS_TEXT) from err
    try:
        from builtin_interfaces.msg import Duration
        from control_msgs.action import FollowJointTrajectory
        from trajectory_msgs.msg import JointTrajectoryPoint
    except ImportError as err:
        raise LinkError(NO_CONTROL_MSGS_TEXT) from err
    return SimpleNamespace(rclpy=rclpy, Context=Context, SingleThreadedExecutor=SingleThreadedExecutor,
                           ActionClient=ActionClient, get_action_names_and_types=get_action_names_and_types,
                           FollowJointTrajectory=FollowJointTrajectory, JointTrajectoryPoint=JointTrajectoryPoint,
                           Duration=Duration)


class TrajectoryExecutor:
    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    @property
    def ready(self) -> bool:
        """True when a controller to send to has been found."""
        raise NotImplementedError

    def execute(self, trajectory) -> None:
        """Start the movement and return at once. Raises ExecError when it cannot even be sent."""
        raise NotImplementedError

    def cancel(self) -> None:
        raise NotImplementedError

    def status(self) -> ExecStatus:
        raise NotImplementedError


class RclpyTrajectoryExecutor(TrajectoryExecutor):
    def __init__(self, importer=default_importer, action_name: str | None = None, wait_s: float = 1.0) -> None:
        self._importer = importer
        self.action_name = action_name           # None: look for the controller
        self._wait_s = wait_s
        self._lock = threading.Lock()
        self._status = ExecStatus()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._ros = None
        self._context = self._node = self._executor = self._client = self._handle = None
        self._client_name: str | None = None
        self._total_s = 1.0

    # ---- connection ---------------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None:
            return
        ros = self._importer()
        try:
            context = ros.Context()
            ros.rclpy.init(context=context)
            node = ros.rclpy.create_node("robot_arm_ui_executor", context=context)
            executor = ros.SingleThreadedExecutor(context=context)
            executor.add_node(node)
        except Exception as err:
            raise LinkError(f"Could not connect to ROS 2: {err}") from err
        self._ros, self._context, self._node, self._executor = ros, context, node, executor
        self._stop.clear()
        self._thread = threading.Thread(target=self._spin, name="trajectory-executor", daemon=True)
        self._thread.start()

    def _spin(self) -> None:
        while not self._stop.is_set():
            try:
                self._executor.spin_once(timeout_sec=0.1)
            except Exception:
                if self._stop.is_set():
                    break
                time.sleep(0.1)

    def stop(self) -> None:
        if self._thread is None:
            return
        self.cancel()
        self._stop.set()
        self._thread.join(timeout=2.0)
        for step in (lambda: self._executor.shutdown(), lambda: self._node.destroy_node(),
                     lambda: self._context.try_shutdown()):
            try:
                step()
            except Exception:
                pass
        self._thread = None
        self._client = self._handle = self._client_name = None

    def _find_action(self) -> str | None:
        if self.action_name:
            return self.action_name
        try:
            found = self._ros.get_action_names_and_types(self._node)
        except Exception:
            return None
        names = sorted(n for n, types in found if ACTION_TYPE in types)
        return names[0] if names else None

    @property
    def ready(self) -> bool:
        if self._thread is None:
            return False
        name = self._find_action()
        if name is None:
            return False
        client = self._client_for(name)
        try:
            return bool(client.server_is_ready())
        except Exception:
            return False

    def _client_for(self, name: str):
        if self._client is None or self._client_name != name:
            self._client = self._ros.ActionClient(self._node, self._ros.FollowJointTrajectory, name)
            self._client_name = name
        return self._client

    # ---- running a movement -----------------------------------------------------------
    def _set(self, state: str, message: str = "", progress: float | None = None) -> None:
        with self._lock:
            self._status = ExecStatus(state, message, self._status.progress if progress is None else progress)

    def status(self) -> ExecStatus:
        with self._lock:
            return ExecStatus(self._status.state, self._status.message, self._status.progress)

    def execute(self, trajectory) -> None:
        if self._thread is None:
            raise ExecError("Not connected to ROS. Press Connect first.")
        if self.status().busy:
            raise ExecError("A movement is already running. Press Stop first.")
        name = self._find_action()
        if name is None:
            raise ExecError(NO_CONTROLLER_TEXT)
        client = self._client_for(name)
        if not client.wait_for_server(timeout_sec=self._wait_s):
            raise ExecError(f"The controller '{name}' is not answering. Is the simulated robot still running?")
        ros = self._ros
        goal = ros.FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(trajectory.joint_names)
        points = []
        for t, row in zip(trajectory.times, trajectory.positions):
            point = ros.JointTrajectoryPoint()
            point.positions = [float(v) for v in row]
            when = float(t) + START_DELAY_S
            point.time_from_start = ros.Duration(sec=int(when), nanosec=int(round((when - int(when)) * 1e9)))
            points.append(point)
        goal.trajectory.points = points
        self._total_s = float(trajectory.times[-1]) + START_DELAY_S
        self._handle = None
        self._set(SENDING, f"Sending to {name}...", 0.0)
        try:
            future = client.send_goal_async(goal, feedback_callback=self._on_feedback)
            future.add_done_callback(self._on_response)
        except Exception as err:
            self._set(FAILED, f"Could not send the movement: {err}")
            raise ExecError(f"Could not send the movement: {err}") from err

    def _on_feedback(self, msg) -> None:
        try:
            t = msg.feedback.desired.time_from_start
            progress = min(1.0, (t.sec + t.nanosec * 1e-9) / self._total_s)
        except Exception:
            return
        with self._lock:
            if self._status.state == RUNNING:
                self._status = ExecStatus(RUNNING, self._status.message, progress)

    def _on_response(self, future) -> None:
        try:
            handle = future.result()
        except Exception as err:
            self._set(FAILED, f"The controller did not answer: {err}")
            return
        if not handle.accepted:
            self._set(FAILED, "The controller refused the movement. It may be busy, or the robot is not at the start pose.")
            return
        self._handle = handle
        self._set(RUNNING, "Running on the robot.", 0.0)
        try:
            handle.get_result_async().add_done_callback(self._on_result)
        except Exception as err:
            self._set(FAILED, f"Lost contact with the controller: {err}")

    def _on_result(self, future) -> None:
        try:
            wrapped = future.result()
            status, code = int(wrapped.status), int(wrapped.result.error_code)
            text = str(getattr(wrapped.result, "error_string", "") or "")
        except Exception as err:
            self._set(FAILED, f"Lost contact with the controller: {err}")
            return
        if status == 4 and code == 0:
            self._set(SUCCEEDED, "Done. The robot reached the goal.", 1.0)
        elif status == 5:
            self._set(CANCELED, "Stopped.")
        else:
            self._set(FAILED, GOAL_ERRORS.get(code, f"The controller reported error {code}.") + (f" ({text})" if text else ""))

    def cancel(self) -> None:
        handle = self._handle
        if handle is None:
            if self.status().state == SENDING:
                self._set(CANCELED, "Stopped before it started.")
            return
        try:
            handle.cancel_goal_async()
        except Exception:
            pass
        self._set(CANCELED, "Stopping...")


class FakeTrajectoryExecutor(TrajectoryExecutor):
    """For the tests and for trying the app without ROS. Time moves only when `advance()` is called."""

    def __init__(self, ready: bool = True, reject: str | None = None) -> None:
        self._ready = ready
        self.reject = reject               # set to a message: execute() raises it
        self.started = self.stopped = False
        self.sent: list = []
        self.cancelled = 0
        self._status = ExecStatus()
        self._elapsed = 0.0
        self._total = 0.0
        self.fail_after: str | None = None

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    @property
    def ready(self) -> bool:
        return self.started and self._ready

    def execute(self, trajectory) -> None:
        if not self.started:
            raise ExecError("Not connected to ROS. Press Connect first.")
        if self.reject:
            raise ExecError(self.reject)
        if self._status.busy:
            raise ExecError("A movement is already running. Press Stop first.")
        self.sent.append(trajectory)
        self._elapsed, self._total = 0.0, float(trajectory.times[-1]) + START_DELAY_S
        self._status = ExecStatus(RUNNING, "Running on the robot.", 0.0)

    def advance(self, dt: float) -> None:
        if not self._status.busy:
            return
        self._elapsed += dt
        if self.fail_after is not None and self._elapsed > self._total / 2:
            self._status = ExecStatus(FAILED, self.fail_after)
        elif self._elapsed >= self._total:
            self._status = ExecStatus(SUCCEEDED, "Done. The robot reached the goal.", 1.0)
        else:
            self._status = ExecStatus(RUNNING, "Running on the robot.", self._elapsed / self._total)

    def cancel(self) -> None:
        if self._status.busy:
            self.cancelled += 1
            self._status = ExecStatus(CANCELED, "Stopped.", self._status.progress)

    def status(self) -> ExecStatus:
        return ExecStatus(self._status.state, self._status.message, self._status.progress)
