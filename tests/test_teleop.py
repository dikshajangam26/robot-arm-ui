import math
import time

import numpy as np
import pytest

from core.backend import LocalBackend
from core.model.robot_loader import load_robot
from core.teleop import (FRAME_BASE, FRAME_TOOL, MODE_JOINT, MODE_TOOL, SCALE_MAX, SCALE_MIN,
                         TeleopController, jog_joint, jog_tool, normalise_key)
from tests.test_backend import ARM_6


@pytest.fixture(scope="module")
def arm(tmp_path_factory):
    path = tmp_path_factory.mktemp("teleop") / "arm6.urdf"
    path.write_text(ARM_6)
    return load_robot(str(path))


@pytest.fixture()
def backend(arm):
    b = LocalBackend()
    b.set_robot(arm)
    return b


BENT = {"j1": 0.2, "j2": 0.6, "j3": -0.9, "j4": 0.1, "j5": 0.7, "j6": 0.0}   # away from singular poses
NAMES = [f"j{i}" for i in range(1, 7)]


# ---- keys -----------------------------------------------------------------
def test_key_names_are_normalised():
    assert normalise_key("a") == "A"
    assert normalise_key("=") == "+"
    assert normalise_key(" ") == "SPACE"
    assert normalise_key("Escape") == "ESC"
    assert normalise_key("Left") == "LEFT"


def test_number_keys_pick_a_joint_and_ignore_missing_ones():
    c = TeleopController()
    c.state.mode = MODE_TOOL
    assert c.press("3", NAMES).message == "Joint 3: j3"
    assert c.state.joint_index == 2
    assert c.state.mode == MODE_JOINT            # choosing a joint means you want joint mode
    assert "no joint 9" in c.press("9", NAMES).message
    assert c.state.joint_index == 2              # unchanged
    assert c.press("0", NAMES).message == ""     # 0 is not a joint key


def test_mode_speed_stop_and_home_keys():
    c = TeleopController()
    assert c.press("M", NAMES).message.startswith("Tool")
    assert c.state.mode == MODE_TOOL
    c.press("m", NAMES)
    assert c.state.mode == MODE_JOINT
    for _ in range(40):
        c.press("+", NAMES)
    assert c.state.scale == SCALE_MAX
    for _ in range(80):
        c.press("-", NAMES)
    assert c.state.scale == SCALE_MIN
    assert c.press("H", NAMES).action == "home"
    c.press("Space", NAMES)
    assert c.state.paused
    c.press("Space", NAMES)
    assert not c.state.paused
    c.press("Esc", NAMES)
    assert c.state.paused


# ---- joint mode -----------------------------------------------------------
def test_jog_joint_stops_at_the_limit(arm):
    joints = {"j1": 2.79, **{n: 0.0 for n in NAMES[1:]}}
    new, hit = jog_joint(arm, joints, "j1", 0.5)
    assert new["j1"] == pytest.approx(2.8)
    assert hit
    new, hit = jog_joint(arm, joints, "j1", -0.5)
    assert new["j1"] == pytest.approx(2.29) and not hit


def test_joint_mode_moves_only_the_selected_joint_by_speed_times_time(arm, backend):
    c = TeleopController()
    c.press("2", NAMES)
    start = {n: 0.0 for n in NAMES}
    res = c.step(0.05, {"D"}, arm, backend, "tool", start)
    assert res.joints["j2"] == pytest.approx(math.radians(30) * 0.05)
    assert all(res.joints[n] == 0.0 for n in NAMES if n != "j2")
    back = c.step(0.05, {"LEFT"}, arm, backend, "tool", res.joints)
    assert back.joints["j2"] == pytest.approx(0.0, abs=1e-12)
    assert c.step(0.05, {"A", "D"}, arm, backend, "tool", start).joints is None   # they cancel out


def test_speed_scale_and_long_frames_are_limited(arm, backend):
    c = TeleopController()
    c.state.scale = 2.0
    res = c.step(5.0, {"D"}, arm, backend, "tool", {n: 0.0 for n in NAMES})       # a 5 s stall counts as 0.1 s
    assert res.joints["j1"] == pytest.approx(math.radians(30) * 2.0 * 0.1)


def test_nothing_moves_when_paused_or_no_keys_or_wrong_mode(arm, backend):
    c = TeleopController()
    start = {n: 0.0 for n in NAMES}
    assert c.step(0.05, set(), arm, backend, "tool", start).joints is None
    assert c.step(0.05, {"W"}, arm, backend, "tool", start).joints is None        # W means nothing in joint mode
    c.state.paused = True
    assert c.step(0.05, {"D"}, arm, backend, "tool", start).joints is None


def test_reports_a_joint_at_its_limit(arm, backend):
    c = TeleopController()
    res = c.step(0.05, {"D"}, arm, backend, "tool", {"j1": 2.8, **{n: 0.0 for n in NAMES[1:]}})
    assert res.joints is None and res.blocked and "limit" in res.message


# ---- tool mode ------------------------------------------------------------
def tool_pos(backend, joints):
    return backend.forward_kinematics(joints, "tool")[:3, 3]


@pytest.mark.parametrize("key, axis, sign", [("W", 0, 1), ("S", 0, -1), ("A", 1, 1), ("D", 1, -1), ("E", 2, 1), ("Q", 2, -1)])
def test_tool_mode_moves_the_hand_along_the_base_axis(arm, backend, key, axis, sign):
    c = TeleopController()
    c.state.mode = MODE_TOOL
    before = tool_pos(backend, BENT)
    res = c.step(0.1, {key}, arm, backend, "tool", BENT)
    assert res.joints is not None, res.message
    moved = tool_pos(backend, res.joints) - before
    expected = np.zeros(3)
    expected[axis] = sign * 0.1 * 0.1                     # 100 mm/s for 0.1 s = 10 mm
    assert moved == pytest.approx(expected, abs=2e-5)


def test_tool_mode_turns_the_hand_and_keeps_its_position(arm, backend):
    c = TeleopController()
    c.state.mode = MODE_TOOL
    before = backend.forward_kinematics(BENT, "tool")
    res = c.step(0.1, {"J"}, arm, backend, "tool", BENT)   # yaw about the base z axis
    assert res.joints is not None, res.message
    after = backend.forward_kinematics(res.joints, "tool")
    assert after[:3, 3] == pytest.approx(before[:3, 3], abs=2e-5)
    turn = after[:3, :3] @ before[:3, :3].T
    assert math.atan2(turn[1, 0], turn[0, 0]) == pytest.approx(math.radians(30) * 0.1, abs=1e-4)


def test_tool_axes_differ_from_base_axes(arm, backend):
    rot = backend.forward_kinematics(BENT, "tool")[:3, :3]
    delta = np.array([0.01, 0, 0, 0, 0, 0])
    by_base, _ = jog_tool(backend, BENT, "tool", delta, FRAME_BASE)
    by_tool, _ = jog_tool(backend, BENT, "tool", delta, FRAME_TOOL)
    before = tool_pos(backend, BENT)
    assert tool_pos(backend, by_base) - before == pytest.approx([0.01, 0, 0], abs=2e-5)
    assert tool_pos(backend, by_tool) - before == pytest.approx(rot @ [0.01, 0, 0], abs=2e-5)


def test_tool_mode_stops_at_the_edge_of_reach_without_a_long_wait(arm, backend):
    c = TeleopController()
    c.state.mode = MODE_TOOL
    joints = dict(BENT)
    started, blocked = time.monotonic(), None
    for _ in range(200):                                  # keep driving forward until the arm cannot follow
        res = c.step(0.1, {"W"}, arm, backend, "tool", joints)
        if res.blocked:
            blocked = res
            break
        joints = res.joints
    assert blocked is not None and "cannot go further" in blocked.message
    assert time.monotonic() - started < 30
    one = time.monotonic()
    c.step(0.1, {"W"}, arm, backend, "tool", joints)
    assert time.monotonic() - one < 0.5                   # no second-long hunt for a far-away answer
    limits = {j.name: (j.lower, j.upper) for j in arm.movable_joints}
    assert all(limits[n][0] - 1e-9 <= v <= limits[n][1] + 1e-9 for n, v in joints.items())


def test_quick_ik_settings_are_put_back(arm, backend):
    before = (backend.ik_options.restarts, backend.ik_options.time_budget_s)
    jog_tool(backend, BENT, "tool", np.array([0.01, 0, 0, 0, 0, 0]), FRAME_BASE)
    assert (backend.ik_options.restarts, backend.ik_options.time_budget_s) == before


def test_a_big_jump_in_the_answer_is_refused(arm, backend):
    delta = np.array([0.01, 0, 0, 0, 0, 0])
    joints, why = jog_tool(backend, BENT, "tool", delta, FRAME_BASE, max_jump=1e-9)
    assert joints is None and "singular" in why
