"""The ROS link: reading /joint_states, the status line, and the arm following in the window.

There is no ROS in the test machine, so the real source is tested against a fake `rclpy`. The same
code runs on a computer with ROS; only the fake parts change.
"""
from types import SimpleNamespace

import pytest

from core.ros.joint_state_link import (FakeJointStateSource, JointStateSnapshot, LinkError, LinkMonitor,
                                       RclpyJointStateSource, default_importer, ros_python_available)


# ---- a stand-in for rclpy ------------------------------------------------------------------
class FakeNode:
    def __init__(self):
        self.callbacks = []
        self.destroyed = False

    def create_subscription(self, msg_type, topic, callback, qos):
        self.callbacks.append((msg_type, topic, callback, qos))

    def destroy_node(self):
        self.destroyed = True


class FakeContext:
    def __init__(self):
        self.shut_down = False

    def try_shutdown(self):
        self.shut_down = True


class FakeExecutor:
    def __init__(self, context=None):
        self.nodes, self.closed = [], False

    def add_node(self, node):
        self.nodes.append(node)

    def spin_once(self, timeout_sec=0.0):
        import time
        time.sleep(min(timeout_sec, 0.01))

    def shutdown(self):
        self.closed = True


def fake_importer(init_error=None):
    made = SimpleNamespace(nodes=[], contexts=[], executors=[])

    def init(context=None):
        if init_error:
            raise init_error
        made.contexts.append(context)

    def create_node(name, context=None):
        node = FakeNode()
        made.nodes.append(node)
        return node

    def make_executor(context=None):
        ex = FakeExecutor(context)
        made.executors.append(ex)
        return ex

    ros = SimpleNamespace(rclpy=SimpleNamespace(init=init, create_node=create_node), Context=FakeContext,
                          SingleThreadedExecutor=make_executor, qos="sensor-qos", JointState="JointState")
    return (lambda: ros), made


def message(names, positions):
    return SimpleNamespace(name=names, position=positions)


# ---- the real source, against the fake rclpy -----------------------------------------------
def test_source_keeps_the_newest_message():
    importer, made = fake_importer()
    src = RclpyJointStateSource(importer=importer)
    src.start()
    try:
        msg_type, topic, callback, qos = made.nodes[0].callbacks[0]
        assert (msg_type, topic, qos) == ("JointState", "/joint_states", "sensor-qos")
        assert src.latest() is None
        callback(message(["a", "b"], [0.1, 0.2]))
        callback(message(["b", "a", "gripper"], [0.5, 0.4, 0.0]))     # a different order and an extra joint
        snap = src.latest()
        assert snap.positions == {"b": 0.5, "a": 0.4, "gripper": 0.0}
        assert snap.count == 2
    finally:
        src.stop()


def test_messages_without_positions_are_ignored():
    importer, made = fake_importer()
    src = RclpyJointStateSource(importer=importer)
    src.start()
    callback = made.nodes[0].callbacks[0][2]
    callback(message([], []))
    callback(message(["a", "b"], [0.1]))          # fewer positions than names
    assert src.latest() is None
    src.stop()


def test_stop_shuts_everything_down_and_start_twice_is_harmless():
    importer, made = fake_importer()
    src = RclpyJointStateSource(importer=importer)
    src.start()
    src.start()
    assert len(made.nodes) == 1
    src.stop()
    assert made.nodes[0].destroyed and made.executors[0].closed
    assert src.latest() is None
    src.stop()                                     # stopping again does nothing


def test_missing_ros_gives_a_helpful_message():
    def importer():
        raise LinkError("x")
    with pytest.raises(LinkError):
        RclpyJointStateSource(importer=importer).start()
    try:
        import rclpy  # noqa: F401
    except ImportError:
        with pytest.raises(LinkError, match="source /opt/ros/jazzy/setup.bash"):
            default_importer()
        assert not ros_python_available()


def test_ros_error_while_connecting_is_reported_not_raised_raw():
    importer, _ = fake_importer(init_error=RuntimeError("rcl_init failed"))
    with pytest.raises(LinkError, match="rcl_init failed"):
        RclpyJointStateSource(importer=importer).start()


# ---- the status line -------------------------------------------------------------------------
class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def test_monitor_waiting_live_stale_and_missing():
    clock = Clock()
    mon = LinkMonitor(["a", "b"], clock=clock)
    assert mon.check(None).state == "waiting"
    count = 0
    for _ in range(12):                              # 50 messages a second for a quarter of a second
        count += 1
        clock.t += 0.02
        status = mon.check(JointStateSnapshot({"a": 0.0, "b": 0.0}, clock.t, count))
    assert status.state == "live" and "Hz" in status.text and not status.missing
    clock.t += 3.0
    stale = mon.check(JointStateSnapshot({"a": 0.0, "b": 0.0}, clock.t - 3.0, count))
    assert stale.state == "stale" and "3 s" in stale.text
    clock.t += 0.01
    partial = mon.check(JointStateSnapshot({"a": 0.0}, clock.t, count + 1))
    assert partial.missing == ("b",) and "b" in partial.text


# ---- the controller and the window (need Qt) -------------------------------------------------
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from tests.test_robot_loader import TWO_LINK  # noqa: E402
from ui.main_window import MainWindow  # noqa: E402
from ui.moveit_panel import READY, STOPPED  # noqa: E402
from ui.ros_link import RosLinkController  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_controller_sends_only_new_messages_for_known_joints(app):
    fake = FakeJointStateSource()
    ctl = RosLinkController(lambda: fake)
    got, states = [], []
    ctl.jointsReceived.connect(got.append)
    ctl.statusChanged.connect(lambda s, t: states.append(s))
    ctl.start(["j1"])
    assert fake.started and states[-1] == "waiting"
    fake.push({"j1": 0.5, "other": 9.0})
    ctl.poll()
    ctl.poll()                                      # nothing new: no second signal
    assert got == [{"j1": 0.5}]
    assert states[-1] == "live"
    fake.push({"other": 1.0})                       # a message that has none of our joints
    ctl.poll()
    assert got == [{"j1": 0.5}]
    ctl.stop()
    assert fake.stopped and states[-1] == "off" and not ctl.running


@pytest.fixture
def window(app, tmp_path):
    fake = FakeJointStateSource()
    win = MainWindow(source_factory=lambda: fake)
    win.show()
    urdf = tmp_path / "r.urdf"
    urdf.write_text(TWO_LINK)
    assert win.load_robot_file(str(urdf))
    yield win, fake
    win.close()


def test_arm_follows_the_robot_and_sliders_become_read_only(window):
    win, fake = window
    win.follow_act.setChecked(True)
    assert win.link.running and win.joint_panel.following
    assert not win.joint_panel._rows["j1"]["slider"].isEnabled()
    assert not win.joint_panel.zero_button.isEnabled()
    fake.push({"j1": 1.0})
    win.link.poll()
    assert win.joint_panel.values()["j1"] == pytest.approx(1.0, abs=2e-3)
    assert "Live" in win.link_label.text()
    fake.push({"j1": -1.2})
    win.link.poll()
    assert win.joint_panel.values()["j1"] == pytest.approx(-1.2, abs=2e-3)
    win.follow_act.setChecked(False)
    assert not win.link.running and not win.joint_panel.following
    assert win.joint_panel._rows["j1"]["slider"].isEnabled() and win.joint_panel.zero_button.isEnabled()
    assert fake.stopped and win.link_label.text() == ""


def test_values_outside_the_limits_are_held_at_the_limit(window):
    win, fake = window
    win.follow_act.setChecked(True)
    fake.push({"j1": 3.0})                           # the limit is 1.5
    win.link.poll()
    assert win.joint_panel.values()["j1"] == pytest.approx(1.5, abs=2e-3)


def test_follow_without_ros_says_why_and_stays_off(app, tmp_path):
    def no_ros():
        raise LinkError("ROS is missing")
    win = MainWindow(source_factory=no_ros)
    urdf = tmp_path / "r.urdf"
    urdf.write_text(TWO_LINK)
    win.load_robot_file(str(urdf))
    win.follow_act.setChecked(True)
    assert not win.follow_act.isChecked() and not win.joint_panel.following
    assert "unavailable" in win.link_label.text()
    assert "ROS is missing" in win.statusBar().currentMessage()
    win.close()


def test_follow_needs_a_robot(app):
    win = MainWindow(source_factory=FakeJointStateSource)
    win.follow_act.setChecked(True)
    assert not win.follow_act.isChecked() and not win.link.running
    win.close()


def test_loading_another_robot_or_closing_it_stops_following(window, tmp_path):
    win, _ = window
    win.follow_act.setChecked(True)
    other = tmp_path / "o.urdf"
    other.write_text(TWO_LINK)
    win.load_robot_file(str(other))
    assert not win.link.running and not win.follow_act.isChecked()
    win.follow_act.setChecked(True)
    win.close_robot()
    assert not win.link.running and not win.follow_act.isChecked()


def test_following_starts_by_itself_when_moveit_is_ready(window):
    win, _ = window
    win._on_moveit_state(READY)
    assert win.follow_act.isChecked() and win.link.running
    win._on_moveit_state(STOPPED)                    # the person's choice stays; no surprise switch-off
    assert win.follow_act.isChecked()
