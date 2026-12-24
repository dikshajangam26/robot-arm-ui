import math
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from core.backend import BackendError, LocalBackend, MoveItBackend, RobotBackend
from core.kinematics.local import chain_joint_names, geometric_jacobian
from core.model.robot_loader import load_robot, parse_xacro_args
from tests.test_robot_loader import find_ur_xacro

# A simple 6-joint arm (base yaw, shoulder, elbow, wrist roll/pitch/roll) so IK can be tested without the UR files.
ARM_6 = """<?xml version="1.0"?>
<robot name="arm6">
  <link name="base"/><link name="l1"/><link name="l2"/><link name="l3"/><link name="l4"/><link name="l5"/><link name="tool"/>
  <joint name="j1" type="revolute"><parent link="base"/><child link="l1"/><origin xyz="0 0 0.1"/><axis xyz="0 0 1"/><limit lower="-2.8" upper="2.8" velocity="2" effort="10"/></joint>
  <joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/><origin xyz="0 0 0.1"/><axis xyz="0 1 0"/><limit lower="-2.8" upper="2.8" velocity="2" effort="10"/></joint>
  <joint name="j3" type="revolute"><parent link="l2"/><child link="l3"/><origin xyz="0 0 0.4"/><axis xyz="0 1 0"/><limit lower="-2.8" upper="2.8" velocity="3" effort="10"/></joint>
  <joint name="j4" type="revolute"><parent link="l3"/><child link="l4"/><origin xyz="0 0 0.3"/><axis xyz="1 0 0"/><limit lower="-2.8" upper="2.8" velocity="4" effort="10"/></joint>
  <joint name="j5" type="revolute"><parent link="l4"/><child link="l5"/><origin xyz="0 0 0.1"/><axis xyz="0 1 0"/><limit lower="-2.8" upper="2.8" velocity="4" effort="10"/></joint>
  <joint name="j6" type="revolute"><parent link="l5"/><child link="tool"/><origin xyz="0 0 0.1"/><axis xyz="1 0 0"/><limit lower="-2.8" upper="2.8" velocity="4" effort="10"/></joint>
</robot>
"""


@pytest.fixture(scope="module")
def arm6(tmp_path_factory):
    path = tmp_path_factory.mktemp("arm") / "arm6.urdf"
    path.write_text(ARM_6)
    return load_robot(str(path))


@pytest.fixture(scope="module")
def ur5e():
    xacro = find_ur_xacro()
    if xacro is None:
        pytest.skip("ur_description is not installed")
    return load_robot(xacro, parse_xacro_args("name:=ur ur_type:=ur5e"))


def random_joints(model, rng, spread=2.0):
    return {j.name: float(rng.uniform(-spread, spread)) for j in model.movable_joints}


def backend_for(model):
    b = LocalBackend()
    b.set_robot(model)
    return b


def numerical_jacobian(model, joints, link, h=1e-6):
    names = [j.name for j in model.movable_joints]
    cols = []
    for n in names:
        up, down = dict(joints), dict(joints)
        up[n] += h
        down[n] -= h
        Tu, Td = model.link_transforms(up)[link], model.link_transforms(down)[link]
        linear = (Tu[:3, 3] - Td[:3, 3]) / (2 * h)
        angular = Rotation.from_matrix(Tu[:3, :3] @ Td[:3, :3].T).as_rotvec() / (2 * h)
        cols.append(np.concatenate([linear, angular]))
    return np.array(cols).T


# ---- interface ----------------------------------------------------------------------------------------
def test_both_backends_follow_the_same_interface():
    assert isinstance(LocalBackend(), RobotBackend) and isinstance(MoveItBackend(), RobotBackend)
    with pytest.raises(TypeError):
        RobotBackend()  # the interface itself cannot be used directly


def test_moveit_backend_is_honest_before_it_is_connected():
    b = MoveItBackend()
    assert not b.available and "not connected" in b.status_text
    with pytest.raises(BackendError, match="not connected"):
        b.forward_kinematics({}, "tool0")
    with pytest.raises(BackendError, match="not connected"):
        b.plan_to_joints({}, {})


def test_local_backend_needs_a_robot_and_a_real_link(arm6):
    b = LocalBackend()
    with pytest.raises(BackendError, match="No robot"):
        b.forward_kinematics({}, "tool")
    b.set_robot(arm6)
    with pytest.raises(BackendError, match="no link called"):
        b.forward_kinematics({}, "nope")
    assert b.available


# ---- kinematics maths ---------------------------------------------------------------------------------------
def test_chain_joint_names(arm6):
    assert chain_joint_names(arm6, "tool") == ["j1", "j2", "j3", "j4", "j5", "j6"]
    assert chain_joint_names(arm6, "l2") == ["j1", "j2"]
    assert chain_joint_names(arm6, "base") == []


def test_jacobian_matches_finite_differences_on_the_test_arm(arm6):
    rng = np.random.default_rng(3)
    for _ in range(10):
        q = random_joints(arm6, rng)
        assert geometric_jacobian(arm6, q, "tool") == pytest.approx(numerical_jacobian(arm6, q, "tool"), abs=1e-5)


def test_jacobian_of_a_middle_link_has_zero_columns_after_it(arm6):
    jac = geometric_jacobian(arm6, random_joints(arm6, np.random.default_rng(4)), "l2")
    assert np.allclose(jac[:, 2:], 0)   # joints j3..j6 sit after l2 and cannot move it
    assert not np.allclose(jac[:, :2], 0)


def test_jacobian_matches_finite_differences_on_the_real_ur5e(ur5e):
    rng = np.random.default_rng(5)
    for _ in range(5):
        q = random_joints(ur5e, rng, 3.0)
        assert geometric_jacobian(ur5e, q, "tool0") == pytest.approx(numerical_jacobian(ur5e, q, "tool0"), abs=1e-5)


# ---- inverse kinematics -------------------------------------------------------------------------------------
def test_ik_reaches_reachable_targets_on_the_test_arm(arm6):
    b, rng = backend_for(arm6), np.random.default_rng(11)
    for _ in range(20):
        q = random_joints(arm6, rng, 2.0)
        target = b.forward_kinematics(q, "tool")
        seed = {n: v + float(rng.normal(0, 0.3)) for n, v in q.items()}
        result = b.inverse_kinematics(target, "tool", seed)
        assert result.success, result.message
        reached = b.forward_kinematics(result.joints, "tool")
        assert np.linalg.norm(reached[:3, 3] - target[:3, 3]) < 1e-4
        assert np.allclose(reached[:3, :3], target[:3, :3], atol=1e-3)
        assert all(-2.8 - 1e-9 <= v <= 2.8 + 1e-9 for v in result.joints.values())   # inside the joint limits


def test_ik_reaches_reachable_targets_on_the_real_ur5e(ur5e):
    b, rng = backend_for(ur5e), np.random.default_rng(12)
    for _ in range(10):
        q = random_joints(ur5e, rng, 2.5)
        target = b.forward_kinematics(q, "tool0")
        seed = {n: v + float(rng.normal(0, 0.4)) for n, v in q.items()}
        result = b.inverse_kinematics(target, "tool0", seed)
        assert result.success, result.message
        assert np.linalg.norm(b.forward_kinematics(result.joints, "tool0")[:3, 3] - target[:3, 3]) < 1e-4


def test_ik_says_so_when_the_target_is_out_of_reach(arm6):
    b = backend_for(arm6)
    far = np.eye(4)
    far[:3, 3] = [5, 0, 0]
    start = time.monotonic()
    result = b.inverse_kinematics(far, "tool")
    assert not result.success and "No solution" in result.message
    assert result.joints is not None                      # the closest try is still returned
    assert time.monotonic() - start < 3.0                 # it gives up in reasonable time


# ---- planning ---------------------------------------------------------------------------------------------
def test_plan_to_joints_starts_and_ends_where_asked_and_respects_speed_limits(arm6):
    b = backend_for(arm6)
    start = {n: 0.0 for n in ("j1", "j2", "j3", "j4", "j5", "j6")}
    goal = dict(start, j1=1.5, j2=-1.0, j6=2.0)
    result = b.plan_to_joints(start, goal)
    assert result.success
    traj = result.trajectory
    assert traj.point(0) == pytest.approx(start)
    assert traj.point(len(traj.times) - 1) == pytest.approx(goal)
    assert traj.times[0] == 0 and np.all(np.diff(traj.times) > 0)
    speeds = np.abs(np.diff(traj.positions, axis=0)) / np.diff(traj.times)[:, None]
    limits = np.array([2, 2, 3, 4, 4, 4], dtype=float)
    assert np.all(speeds <= limits * 1.02)                # never faster than the robot file allows
    assert np.allclose(traj.positions[0], 0) and np.allclose(speeds[0], 0, atol=0.3)   # eases out of the start


def test_plan_rejects_goals_outside_the_limits(arm6):
    b = backend_for(arm6)
    start = {n: 0.0 for n in ("j1", "j2", "j3", "j4", "j5", "j6")}
    result = b.plan_to_joints(start, dict(start, j3=3.5))
    assert not result.success and "j3" in result.message and "limits" in result.message
    assert result.trajectory is None


def test_plan_to_pose_ends_at_the_target(arm6):
    b, rng = backend_for(arm6), np.random.default_rng(21)
    q = random_joints(arm6, rng, 1.5)
    target = b.forward_kinematics(q, "tool")
    start = {j.name: 0.0 for j in arm6.movable_joints}
    result = b.plan_to_pose(start, target, "tool")
    assert result.success, result.message
    last = result.trajectory.point(len(result.trajectory.times) - 1)
    assert np.linalg.norm(b.forward_kinematics(last, "tool")[:3, 3] - target[:3, 3]) < 1e-4


def test_plan_to_pose_reports_unreachable_targets(arm6):
    far = np.eye(4)
    far[:3, 3] = [5, 0, 0]
    result = backend_for(arm6).plan_to_pose({j.name: 0.0 for j in arm6.movable_joints}, far, "tool")
    assert not result.success and "No solution" in result.message


def test_ik_never_returns_joints_outside_the_limits(tmp_path):
    # Narrow limits on j2 and j3, and targets made from poses that break them: the answer must stay inside anyway.
    xml = ARM_6.replace('name="j2" type="revolute"><parent link="l1"/><child link="l2"/><origin xyz="0 0 0.1"/><axis xyz="0 1 0"/><limit lower="-2.8" upper="2.8"',
                        'name="j2" type="revolute"><parent link="l1"/><child link="l2"/><origin xyz="0 0 0.1"/><axis xyz="0 1 0"/><limit lower="-0.3" upper="0.3"')
    assert xml != ARM_6
    path = tmp_path / "narrow.urdf"
    path.write_text(xml)
    model = load_robot(str(path))
    b, rng = backend_for(model), np.random.default_rng(31)
    wide = backend_for(load_robot(_write(tmp_path, ARM_6)))
    outside = 0
    for _ in range(15):
        q = random_joints(model, rng, 2.0)
        target = wide.forward_kinematics(q, "tool")       # made with the wide-limit arm, so j2 may be far outside 0.3
        result = b.inverse_kinematics(target, "tool", {n: 0.0 for n in q})
        assert result.joints is not None
        assert -0.3 - 1e-9 <= result.joints["j2"] <= 0.3 + 1e-9
        outside += abs(q["j2"]) > 0.3
    assert outside >= 5                                    # the test really does ask for the impossible


def _write(tmp_path, text):
    p = tmp_path / "wide.urdf"
    p.write_text(text)
    return str(p)


def test_the_kinematics_module_can_be_imported_on_its_own():
    # a circular import once broke this when nothing else had been imported first
    import subprocess
    import sys
    for module in ("core.kinematics.local", "core.moveit.config_package", "core.backend"):
        done = subprocess.run([sys.executable, "-c", f"import {module}"], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
