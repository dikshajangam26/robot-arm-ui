"""Read the robot's joint angles from ROS 2 (the /joint_states topic). No Qt in here.

`RclpyJointStateSource` is the real thing. It listens in a background thread and keeps only the newest
message, so the window can read it whenever it likes. `LinkMonitor` turns "what arrived and when" into a
short status for the person ("Live, 50 Hz" / "Waiting..." / "No data for 3 s").
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from types import SimpleNamespace

DEFAULT_TOPIC = "/joint_states"
STALE_AFTER_S = 1.5
NO_ROS_TEXT = ("ROS 2 Python packages (rclpy, sensor_msgs) were not found. Close the app and open it again from a "
               "terminal where ROS is loaded:  source /opt/ros/jazzy/setup.bash")


class LinkError(Exception):
    """The ROS link cannot start. The message is safe to show to the user."""


@dataclass
class JointStateSnapshot:
    positions: dict          # {joint name: radians or metres}, exactly as the topic sent them
    received_at: float       # time.monotonic() when it arrived here
    count: int               # how many messages have arrived since start (1, 2, 3, ...)


class JointStateSource:
    """What the window needs from a source of joint angles."""

    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def latest(self) -> JointStateSnapshot | None:
        raise NotImplementedError


def default_importer() -> SimpleNamespace:
    """Import the ROS 2 Python parts, or raise LinkError saying what to do."""
    try:
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import JointState
    except ImportError as err:
        raise LinkError(NO_ROS_TEXT) from err
    return SimpleNamespace(rclpy=rclpy, Context=Context, SingleThreadedExecutor=SingleThreadedExecutor,
                           qos=qos_profile_sensor_data, JointState=JointState)


def ros_python_available(importer=default_importer) -> bool:
    try:
        importer()
    except LinkError:
        return False
    return True


class RclpyJointStateSource(JointStateSource):
    """Subscribes to /joint_states with its own ROS context, so it never disturbs anything else."""

    def __init__(self, topic: str = DEFAULT_TOPIC, importer=default_importer, clock=time.monotonic) -> None:
        self.topic = topic
        self._importer = importer
        self._clock = clock
        self._lock = threading.Lock()
        self._latest: JointStateSnapshot | None = None
        self._count = 0
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._ros = None
        self._context = self._node = self._executor = None

    def start(self) -> None:
        if self._thread is not None:
            return
        ros = self._importer()
        try:
            context = ros.Context()
            ros.rclpy.init(context=context)
            node = ros.rclpy.create_node("robot_arm_ui_joint_states", context=context)
            node.create_subscription(ros.JointState, self.topic, self._on_message, ros.qos)
            executor = ros.SingleThreadedExecutor(context=context)
            executor.add_node(node)
        except Exception as err:   # rclpy raises many kinds of errors here
            raise LinkError(f"Could not connect to ROS 2: {err}") from err
        self._ros, self._context, self._node, self._executor = ros, context, node, executor
        self._stop.clear()
        self._thread = threading.Thread(target=self._spin, name="joint-state-link", daemon=True)
        self._thread.start()

    def _spin(self) -> None:
        while not self._stop.is_set():
            try:
                self._executor.spin_once(timeout_sec=0.1)
            except Exception:       # a late message while shutting down must not kill the thread loudly
                if self._stop.is_set():
                    break
                time.sleep(0.1)

    def _on_message(self, msg) -> None:
        names, values = list(msg.name), list(msg.position)
        if not names or len(values) < len(names):
            return                  # a message without positions (velocity-only) carries nothing for us
        with self._lock:
            self._count += 1
            self._latest = JointStateSnapshot({n: float(v) for n, v in zip(names, values)},
                                              self._clock(), self._count)

    def latest(self) -> JointStateSnapshot | None:
        with self._lock:
            return self._latest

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
        with self._lock:
            self._latest = None
            self._count = 0


class FakeJointStateSource(JointStateSource):
    """Joint angles pushed in by hand. Used by the tests and for trying the app without ROS."""

    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._latest: JointStateSnapshot | None = None
        self._count = 0
        self.started = self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def push(self, positions: dict) -> None:
        self._count += 1
        self._latest = JointStateSnapshot(dict(positions), self._clock(), self._count)

    def latest(self) -> JointStateSnapshot | None:
        return self._latest


@dataclass
class LinkStatus:
    state: str        # "waiting", "live" or "stale"
    text: str
    missing: tuple = ()   # robot joints the topic did not mention


class LinkMonitor:
    """Works out the status line from the newest snapshot. Call `check` as often as you like."""

    def __init__(self, wanted_joints, clock=time.monotonic) -> None:
        self.wanted = list(wanted_joints)
        self._clock = clock
        self._seen: deque = deque()      # (time, count) pairs from the last second or so

    def check(self, snap: JointStateSnapshot | None) -> LinkStatus:
        now = self._clock()
        if snap is None:
            return LinkStatus("waiting", "Waiting for /joint_states (is MoveIt running?)")
        self._seen.append((now, snap.count))
        while self._seen and now - self._seen[0][0] > 1.0:
            self._seen.popleft()
        age = now - snap.received_at
        missing = tuple(n for n in self.wanted if n not in snap.positions)
        if age > STALE_AFTER_S:
            return LinkStatus("stale", f"No joint data for {age:.0f} s", missing)
        span = self._seen[-1][0] - self._seen[0][0]
        rate = (self._seen[-1][1] - self._seen[0][1]) / span if span > 0.2 else 0.0
        text = f"Live, {rate:.0f} Hz" if rate >= 0.5 else "Live"
        if missing:
            text += f" (no data for {', '.join(missing)})"
        return LinkStatus("live", text, missing)
