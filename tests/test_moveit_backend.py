"""Step 11: kinematics through MoveIt's services.

There is no ROS in the test machine. The real client is tested against a fake `rclpy` with fake services, and
the backend and the window are tested against `FakeMoveItServices`, which answers with our own maths.
"""
import time
from types import SimpleNamespace

import numpy as np
import pytest

from core.backend import BackendError, LocalBackend, MoveItBackend
from core.model.robot_loader import load_robot
from core.moveit.config_package import best_group, parse_srdf
from core.ros.joint_state_link import LinkError
from core.ros.moveit_services import (ERROR_TEXT, FK_SERVICE, IK_SERVICE, PLAN_SERVICE, FakeMoveItServices,
                                      RclpyMoveItServices, ServiceError, default_importer)
from core.teleop import FRAME_BASE, jog_tool
from tests.test_backend import ARM_6

BENT = {"j1": 0.2, "j2": 0.6, "j3": -0.9, "j4": 0.1, "j5": 0.7, "j6": 0.3}


@pytest.fixture(scope="module")
def arm(tmp_path_factory):
    path = tmp_path_factory.mktemp("moveit") / "arm6.urdf"
    path.write_text(ARM_6)
    return load_robot(str(path))


# ---- a stand-in for rclpy and for move_group's two services ---------------------------------
def make_request():
    return SimpleNamespace(
        header=SimpleNamespace(frame_id=""), fk_link_names=[],
        robot_state=SimpleNamespace(joint_state=SimpleNamespace(name=[], position=[])),
        ik_request=SimpleNamespace(
            group_name="", ik_link_name="", avoid_collisions=True, timeout=SimpleNamespace(sec=0, nanosec=0),
            robot_state=SimpleNamespace(joint_state=SimpleNamespace(name=[], position=[])),
            pose_stamped=SimpleNamespace(header=SimpleNamespace(frame_id=""), pose=SimpleNamespace(
                position=SimpleNamespace(x=0, y=0, z=0), orientation=SimpleNamespace(x=0, y=0, z=0, w=1)))))


def make_plan_request():
    state = lambda: SimpleNamespace(joint_state=SimpleNamespace(name=[], position=[]), is_diff=True)
    return SimpleNamespace(motion_plan_request=SimpleNamespace(
        group_name="", start_state=state(), goal_constraints=[], num_planning_attempts=0, allowed_planning_time=0.0,
        max_velocity_scaling_factor=0.0, max_acceleration_scaling_factor=0.0))


def plan_reply(code=1, names=("j1", "j2"), points=((0.0, (0.0, 0.0)), (1.5, (0.5, -0.5)))):
    pts = [SimpleNamespace(time_from_start=SimpleNamespace(sec=int(t), nanosec=int(round((t - int(t)) * 1e9))),
                           positions=list(q)) for t, q in points]
    return SimpleNamespace(motion_plan_response=SimpleNamespace(
        error_code=SimpleNamespace(val=code),
        trajectory=SimpleNamespace(joint_trajectory=SimpleNamespace(joint_names=list(names), points=pts))))


class FakeFuture:
    def __init__(self, result=None, finished=True):
        self._result, self._callbacks, self.finished = result, [], finished
        if finished:
            pass

    def add_done_callback(self, cb):
        if self.finished:
            cb(self)
        else:
            self._callbacks.append(cb)

    def result(self):
        return self._result


class FakeClient:
    def __init__(self, service, reply, ready=True):
        self.service, self.reply, self.ready, self.requests, self.removed = service, reply, ready, [], []

    def service_is_ready(self):
        return self.ready

    def call_async(self, request):
        self.requests.append(request)
        reply = self.reply(request) if callable(self.reply) else self.reply
        return FakeFuture(reply, finished=reply is not None)

    def remove_pending_request(self, future):
        self.removed.append(future)


class FakeNode:
    def __init__(self, clients):
        self.clients, self.destroyed = clients, False

    def create_client(self, srv_type, name):
        return self.clients[name]

    def destroy_node(self):
        self.destroyed = True


class FakeContext:
    shut_down = False

    def try_shutdown(self):
        self.shut_down = True


class FakeExecutor:
    def __init__(self, context=None):
        self.closed = False

    def add_node(self, node):
        pass

    def spin_once(self, timeout_sec=0.0):
        time.sleep(min(timeout_sec, 0.01))

    def shutdown(self):
        self.closed = True


def fk_reply(code=1, pose=((0.1, 0.2, 0.3), (0.0, 0.0, 0.0, 1.0))):
    stamped = SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(x=pose[0][0], y=pose[0][1], z=pose[0][2]),
                                                   orientation=SimpleNamespace(x=pose[1][0], y=pose[1][1], z=pose[1][2], w=pose[1][3])))
    return SimpleNamespace(error_code=SimpleNamespace(val=code), pose_stamped=[stamped] if code == 1 else [])


def ik_reply(code=1, names=("j1", "j2", "extra"), values=(0.5, -0.5, 9.0)):
    return SimpleNamespace(error_code=SimpleNamespace(val=code),
                           solution=SimpleNamespace(joint_state=SimpleNamespace(name=list(names), position=list(values))))


def fake_ros(fk=None, ik=None, plan=None):
    clients = {FK_SERVICE: FakeClient(FK_SERVICE, fk if fk is not None else fk_reply()),
               IK_SERVICE: FakeClient(IK_SERVICE, ik if ik is not None else ik_reply()),
               PLAN_SERVICE: FakeClient(PLAN_SERVICE, plan if plan is not None else plan_reply())}
    made = SimpleNamespace(clients=clients, nodes=[])

    def create_node(name, context=None):
        node = FakeNode(clients)
        made.nodes.append((name, node))
        return node

    ros = SimpleNamespace(rclpy=SimpleNamespace(init=lambda context=None: None, create_node=create_node),
                          Context=FakeContext, SingleThreadedExecutor=FakeExecutor,
                          GetPositionFK=SimpleNamespace(Request=make_request), GetPositionIK=SimpleNamespace(Request=make_request),
                          GetMotionPlan=SimpleNamespace(Request=make_plan_request),
                          Constraints=lambda: SimpleNamespace(joint_constraints=[]),
                          JointConstraint=lambda: SimpleNamespace(joint_name="", position=0.0, tolerance_above=0.0,
                                                                  tolerance_below=0.0, weight=0.0))
    return (lambda: ros), made


@pytest.fixture()
def services():
    importer, made = fake_ros()
    svc = RclpyMoveItServices(importer=importer, timeout_s=0.2)
    svc.start()
    yield svc, made
    svc.stop()


# ---- the real client, against the fake rclpy ----------------------------------------------------
def test_starting_makes_two_clients_with_the_right_service_names(services):
    svc, made = services
    assert made.nodes[0][0] == "robot_arm_ui_moveit_services"
    assert made.clients[FK_SERVICE].service == "/compute_fk" and made.clients[IK_SERVICE].service == "/compute_ik"
    assert svc.ready


def test_not_ready_until_both_services_exist(services):
    svc, made = services
    made.clients[IK_SERVICE].ready = False
    assert not svc.ready
    made.clients[IK_SERVICE].ready = True
    made.clients[FK_SERVICE].ready = False
    assert not svc.ready


def test_forward_kinematics_request_and_answer(services):
    svc, made = services
    position, quat = svc.compute_fk({"j1": 0.1, "j2": -0.2}, "base", "tool")
    sent = made.clients[FK_SERVICE].requests[0]
    assert sent.header.frame_id == "base" and sent.fk_link_names == ["tool"]
    assert sent.robot_state.joint_state.name == ["j1", "j2"] and sent.robot_state.joint_state.position == [0.1, -0.2]
    assert position == [0.1, 0.2, 0.3] and quat == [0.0, 0.0, 0.0, 1.0]


def test_inverse_kinematics_request_and_answer(services):
    svc, made = services
    found, joints, message = svc.compute_ik("arm", "base", "tool", [0.3, 0.0, 0.5], [0, 0, 0, 1], {"j1": 0.0, "j2": 0.1},
                                            timeout_s=0.25)
    ik = made.clients[IK_SERVICE].requests[0].ik_request
    assert (ik.group_name, ik.ik_link_name, ik.avoid_collisions) == ("arm", "tool", False)
    assert (ik.timeout.sec, ik.timeout.nanosec) == (0, 250_000_000)
    assert ik.pose_stamped.header.frame_id == "base"
    assert (ik.pose_stamped.pose.position.x, ik.pose_stamped.pose.position.z) == (0.3, 0.5)
    assert ik.pose_stamped.pose.orientation.w == 1.0
    assert ik.robot_state.joint_state.name == ["j1", "j2"]
    assert found and joints == {"j1": 0.5, "j2": -0.5, "extra": 9.0} and message == "ok"


@pytest.mark.parametrize("code", [-31, -15, -6, -21])
def test_ik_failures_come_back_as_a_readable_message(code):
    importer, made = fake_ros(ik=ik_reply(code))
    svc = RclpyMoveItServices(importer=importer)
    svc.start()
    try:
        found, joints, message = svc.compute_ik("arm", "base", "tool", [0, 0, 0], [0, 0, 0, 1], {})
        assert not found and joints == {} and message == ERROR_TEXT[code]
    finally:
        svc.stop()


def test_fk_error_code_raises_a_service_error():
    importer, _ = fake_ros(fk=fk_reply(-18))
    svc = RclpyMoveItServices(importer=importer)
    svc.start()
    try:
        with pytest.raises(ServiceError, match="link name"):
            svc.compute_fk({}, "base", "nope")
    finally:
        svc.stop()


def test_a_silent_move_group_times_out_instead_of_freezing():
    class Silent(FakeClient):
        def call_async(self, request):
            self.requests.append(request)
            return FakeFuture(None, finished=False)

    importer, made = fake_ros()
    made.clients[FK_SERVICE] = Silent(FK_SERVICE, None)
    svc = RclpyMoveItServices(importer=importer, timeout_s=0.1)
    svc.start()
    try:
        started = time.monotonic()
        with pytest.raises(ServiceError, match="did not answer"):
            svc.compute_fk({}, "base", "tool")
        assert time.monotonic() - started < 1.0
        assert len(made.clients[FK_SERVICE].removed) == 1        # the abandoned request is cleaned up
    finally:
        svc.stop()


def test_calls_before_start_and_after_stop_are_refused():
    importer, _ = fake_ros()
    svc = RclpyMoveItServices(importer=importer)
    assert not svc.ready
    with pytest.raises(ServiceError, match="not connected"):
        svc.compute_fk({}, "base", "tool")
    svc.start()
    svc.stop()
    assert not svc.ready


def test_stop_shuts_everything_down_and_start_is_repeatable():
    importer, made = fake_ros()
    svc = RclpyMoveItServices(importer=importer)
    svc.start()
    svc.start()                                      # a second start does nothing
    assert len(made.nodes) == 1
    node, context = made.nodes[0][1], svc._context
    svc.stop()
    assert node.destroyed and context.shut_down
    svc.stop()                                       # and a second stop is harmless


def test_start_failure_is_a_readable_error():
    def bad_importer():
        raise LinkError("no ROS here")

    with pytest.raises(LinkError, match="no ROS here"):
        RclpyMoveItServices(importer=bad_importer).start()


def test_default_importer_explains_what_is_missing_without_ros():
    try:
        default_importer()
    except LinkError as err:
        assert "ROS 2" in str(err) or "moveit_msgs" in str(err)


# ---- the backend ---------------------------------------------------------------------------------
@pytest.fixture()
def backend(arm):
    b = MoveItBackend(FakeMoveItServices)
    b.set_robot(arm)
    b.connect()
    b.group = "arm"
    return b


def test_switched_off_until_connected(arm):
    b = MoveItBackend(FakeMoveItServices)
    b.set_robot(arm)
    assert not b.available and b.status_text == "MoveIt (not connected)"
    with pytest.raises(BackendError, match="not connected"):
        b.forward_kinematics(BENT, "tool")
    b.connect()
    assert b.available and b.services.started
    assert b.services.model is arm                    # the services are told which robot is loaded
    b.disconnect()
    assert not b.available and b.services is None


def test_waiting_status_while_the_services_are_not_up(arm):
    b = MoveItBackend(lambda: FakeMoveItServices(ready=False))
    b.set_robot(arm)
    b.connect()
    assert not b.available and "waiting" in b.status_text


def test_forward_kinematics_matches_the_local_backend(arm, backend):
    local = LocalBackend()
    local.set_robot(arm)
    assert backend.forward_kinematics(BENT, "tool") == pytest.approx(local.forward_kinematics(BENT, "tool"), abs=1e-9)
    assert backend.services.calls[0][2:] == ("base", "tool")          # asked in the robot's base frame


def test_inverse_kinematics_round_trip(arm, backend):
    target = backend.forward_kinematics(BENT, "tool")
    seed = {n: v + 0.05 for n, v in BENT.items()}
    result = backend.inverse_kinematics(target, "tool", seed)
    assert result.success and "group arm" in result.message
    assert backend.forward_kinematics(result.joints, "tool")[:3, 3] == pytest.approx(target[:3, 3], abs=1e-4)
    kind, group, frame, link, position, quat, sent_seed = [c for c in backend.services.calls if c[0] == "ik"][-1]
    assert (kind, group, frame, link) == ("ik", "arm", "base", "tool") and sent_seed == seed


def test_ik_keeps_only_our_joints_and_fills_the_rest_from_the_seed(arm):
    class Odd(FakeMoveItServices):
        def compute_ik(self, *args, **kwargs):
            return True, {"j1": 0.4, "not_ours": 7.0}, "ok"

    b = MoveItBackend(Odd)
    b.set_robot(arm)
    b.connect()
    b.group = "arm"
    result = b.inverse_kinematics(np.eye(4), "tool", seed={"j2": 0.3})
    assert result.joints["j1"] == 0.4 and result.joints["j2"] == 0.3 and "not_ours" not in result.joints
    assert set(result.joints) == {f"j{i}" for i in range(1, 7)}


def test_unreachable_pose_is_a_failed_result_not_an_exception(arm, backend):
    far = np.eye(4)
    far[:3, 3] = [5.0, 0.0, 0.0]
    result = backend.inverse_kinematics(far, "tool", BENT)
    assert not result.success and result.joints is None and "No inverse kinematics solution" in result.message


def test_ik_needs_a_planning_group(arm, backend):
    backend.group = None
    with pytest.raises(BackendError, match="planning group"):
        backend.inverse_kinematics(np.eye(4), "tool", BENT)


def test_service_trouble_becomes_a_backend_error_the_window_can_show(backend):
    backend.services.fail_with = "MoveIt did not answer (forward kinematics) within 1 s. Is it still running?"
    with pytest.raises(BackendError, match="did not answer"):
        backend.forward_kinematics(BENT, "tool")
    with pytest.raises(BackendError, match="did not answer"):
        backend.inverse_kinematics(np.eye(4), "tool", BENT)


def test_teleop_tool_mode_works_through_the_moveit_backend(arm, backend):
    delta = np.array([0.0, 0.0, 0.01, 0, 0, 0])
    before = backend.forward_kinematics(BENT, "tool")[:3, 3]
    joints, why = jog_tool(backend, BENT, "tool", delta, FRAME_BASE)
    assert joints is not None, why
    assert backend.forward_kinematics(joints, "tool")[:3, 3] - before == pytest.approx([0, 0, 0.01], abs=2e-5)


# ---- choosing the planning group -----------------------------------------------------------------
def test_best_group_is_the_one_that_moves_most_of_the_robot(arm, tmp_path):
    srdf = tmp_path / "arm6.srdf"
    srdf.write_text("""<robot name="arm6">
      <group name="wrist"><joint name="j5"/><joint name="j6"/></group>
      <group name="arm"><chain base_link="base" tip_link="tool"/></group>
      <group name="base_pair"><joint name="j1"/><joint name="j2"/></group>
    </robot>""")
    assert best_group(parse_srdf(srdf), arm) == "arm"
    srdf.write_text('<robot name="arm6"><group name="empty"/></robot>')
    assert best_group(parse_srdf(srdf), arm) is None


# ---- the window ---------------------------------------------------------------------------------
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtTest  # noqa: E402

from ui.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture()
def window(app, tmp_path):
    path = tmp_path / "arm6.urdf"
    path.write_text(ARM_6)
    fake = FakeMoveItServices()
    w = MainWindow(services_factory=lambda: fake)
    w.fake = fake
    assert w.load_robot_file(str(path))
    yield w
    w.close()


def moveit_item_enabled(w):
    return w.backend_combo.model().item(list(w.backends).index("MoveIt")).isEnabled()


def test_moveit_is_greyed_out_until_moveit_is_running(window):
    assert not moveit_item_enabled(window)
    assert window.backend.name == "Local" and window.backend_combo.currentText() == "Local"
    window._on_backend_changed("MoveIt")                       # choosing it anyway changes nothing
    assert window.backend.name == "Local"


def test_it_becomes_choosable_when_moveit_is_ready(window):
    window.moveit_panel.stateChanged.emit("ready")
    assert window.fake.started and moveit_item_enabled(window)
    assert "ready" in window.statusBar().currentMessage()
    window.backend_combo.setCurrentText("MoveIt")
    assert window.backend.name == "MoveIt"
    assert "MoveIt" in window.backend_label.text()


def test_the_tool_readout_comes_from_moveit_once_chosen(window):
    window.moveit_panel.stateChanged.emit("ready")
    window.backend_combo.setCurrentText("MoveIt")
    window.fake.calls.clear()
    window.joint_panel.set_values({"j1": 0.3, "j2": 0.5})
    assert any(call[0] == "fk" for call in window.fake.calls)
    window.backend_combo.setCurrentText("Local")
    window.fake.calls.clear()
    window.joint_panel.set_values({"j1": 0.2})
    assert window.fake.calls == []                            # the Local backend does not ask MoveIt


def test_a_moveit_failure_is_shown_not_raised(window):
    window.moveit_panel.stateChanged.emit("ready")
    window.backend_combo.setCurrentText("MoveIt")
    window.fake.fail_with = "MoveIt did not answer (forward kinematics) within 1 s. Is it still running?"
    window.joint_panel.set_values({"j1": 0.4})
    assert "did not answer" in window.statusBar().currentMessage()


@pytest.mark.parametrize("state", ["stopped", "crashed", "stopping"])
def test_stopping_moveit_falls_back_to_local(window, state):
    window.moveit_panel.stateChanged.emit("ready")
    window.backend_combo.setCurrentText("MoveIt")
    window.moveit_panel.stateChanged.emit(state)
    assert window.backend.name == "Local" and window.backend_combo.currentText() == "Local"
    assert window.fake.stopped and not moveit_item_enabled(window)
    assert "Local backend" in window.statusBar().currentMessage()


def test_missing_ros_is_explained_in_the_status_bar(app, tmp_path):
    def no_ros():
        raise LinkError("ROS 2 Python packages (rclpy, sensor_msgs) were not found.")

    w = MainWindow(services_factory=no_ros)
    try:
        w.moveit_panel.stateChanged.emit("ready")
        assert "not found" in w.statusBar().currentMessage()
        assert not moveit_item_enabled(w)
    finally:
        w.close()


def test_closing_the_window_closes_the_connection(window):
    window.moveit_panel.stateChanged.emit("ready")
    window.close()
    assert window.fake.stopped
    QtTest.QTest.qWait(10)
