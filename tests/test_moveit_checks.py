import os
import subprocess
from pathlib import Path

import pytest

from core.model.robot_loader import load_robot, parse_xacro_args
from core.moveit.checks import ERROR, OK, WARNING, has_errors
from core.moveit.config_package import (ConfigPackage, check_config_package, find_config_packages,
                                        group_joint_names, parse_srdf)
from core.moveit.environment import check_environment, find_ros_install, other_moveit_running
from core.moveit.launching import (LaunchMonitor, build_launch_plan, classify_line, is_noise, parse_extra_args)
from tests.test_backend import ARM_6
from tests.test_robot_loader import find_ur_xacro

JOINTS = ["j1", "j2", "j3", "j4", "j5", "j6"]


@pytest.fixture(scope="module")
def arm6(tmp_path_factory):
    path = tmp_path_factory.mktemp("arm") / "arm6.urdf"
    path.write_text(ARM_6)
    return load_robot(str(path))


def write_package(workspace: Path, name="arm_moveit_config", robot="arm6", base="base", tip="tool", joints=JOINTS,
                  accel=True, controllers=True, built=True, symlink=False, launch="demo.launch.py", solver=True):
    """A package like the MoveIt Setup Assistant writes (and, if asked, the same after `colcon build`)."""
    pkg = workspace / "src" / name
    (pkg / "config").mkdir(parents=True)
    (pkg / "launch").mkdir()
    (pkg / "package.xml").write_text(f'<package format="3"><name>{name}</name></package>')
    if launch:
        (pkg / "launch" / launch).write_text("# launch")
    (pkg / "config" / "arm.srdf").write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<robot name="{robot}">
    <group name="arm"><chain base_link="{base}" tip_link="{tip}"/></group>
    <virtual_joint name="world_joint" type="fixed" parent_frame="world" child_link="{base}"/>
</robot>""")
    if solver == "empty":
        (pkg / "config" / "kinematics.yaml").write_text("arm:\n  kinematics_solver_timeout: 0.005\n")
    elif solver:
        (pkg / "config" / "kinematics.yaml").write_text(
            "arm:\n  kinematics_solver: kdl_kinematics_plugin/KDLKinematicsPlugin\n  kinematics_solver_timeout: 0.005\n")
    lim = "joint_limits:\n" + "".join(
        f"  {j}:\n    has_velocity_limits: true\n    max_velocity: 3.14\n"
        f"    has_acceleration_limits: {'true' if accel else 'false'}\n    max_acceleration: {3.0 if accel else 0}\n"
        for j in joints)
    (pkg / "config" / "joint_limits.yaml").write_text(lim)
    if controllers:
        listed = "".join(f"      - {j}\n" for j in joints)
        (pkg / "config" / "moveit_controllers.yaml").write_text(
            "moveit_simple_controller_manager:\n  controller_names:\n    - jtc\n  jtc:\n    type: FollowJointTrajectory\n"
            f"    joints:\n{listed}")
        (pkg / "config" / "ros2_controllers.yaml").write_text(
            "controller_manager:\n  ros__parameters:\n    jtc:\n      type: joint_trajectory_controller/JointTrajectoryController\n")
    else:
        (pkg / "config" / "moveit_controllers.yaml").write_text(
            "moveit_simple_controller_manager:\n  controller_names: []\n")
    if built:
        share = workspace / "install" / name / "share" / name
        (share / "config").mkdir(parents=True)
        (workspace / "install" / "setup.bash").write_text("# ws")
        for f in (pkg / "config").iterdir():
            if symlink:
                (share / "config" / f.name).symlink_to(f)
            else:
                (share / "config" / f.name).write_text(f.read_text())
    return ConfigPackage(name, pkg, workspace)


def levels(checks):
    return [c.level for c in checks]


def titles(checks, level=None):
    return " | ".join(c.title for c in checks if level is None or c.level == level)


# ---- finding packages --------------------------------------------------------------------------
def test_finder_sees_config_packages_and_ignores_other_packages(tmp_path):
    write_package(tmp_path / "ws")
    other = tmp_path / "ws" / "src" / "not_moveit"
    other.mkdir()
    (other / "package.xml").write_text("<package><name>not_moveit</name></package>")
    found = find_config_packages([tmp_path / "ws" / "src", tmp_path / "nothing-here"])
    assert [p.name for p in found] == ["arm_moveit_config"]
    assert found[0].workspace == tmp_path / "ws"
    # the package folder itself, or the workspace folder, also work
    assert [p.name for p in find_config_packages([found[0].path])] == ["arm_moveit_config"]
    assert [p.name for p in find_config_packages([tmp_path / "ws"])] == ["arm_moveit_config"]


def test_srdf_chain_joints_and_subgroups(arm6, tmp_path):
    pkg = write_package(tmp_path / "ws", base="l1", tip="tool")
    srdf = parse_srdf(pkg.srdf_files()[0])
    assert group_joint_names(srdf, "arm", arm6) == {"j2", "j3", "j4", "j5", "j6"}   # j1 sits before the chain
    assert group_joint_names(srdf, "missing", arm6) == set()


# ---- a good package ------------------------------------------------------------------------------
def test_a_good_package_has_no_errors_or_warnings(arm6, tmp_path):
    checks = check_config_package(write_package(tmp_path / "ws"), arm6)
    assert not [c for c in checks if c.level in (ERROR, WARNING)], titles(checks)
    assert "Every movable joint is in a planning group" in titles(checks)
    assert "Acceleration limits set" in titles(checks)


def test_fixed_joints_inside_the_chain_need_no_limits_or_controller(tmp_path):
    xml = ARM_6.replace("</robot>", '<link name="flange"/><joint name="flange_joint" type="fixed">'
                        '<parent link="tool"/><child link="flange"/></joint></robot>')
    path = tmp_path / "flange.urdf"
    path.write_text(xml)
    model = load_robot(str(path))
    pkg = write_package(tmp_path / "ws", base="base", tip="flange")      # the chain ends behind the fixed joint
    checks = check_config_package(pkg, model)
    assert not [c for c in checks if c.level in (ERROR, WARNING)], titles(checks)
    srdf = parse_srdf(pkg.srdf_files()[0])
    assert group_joint_names(srdf, "arm", model) == set(JOINTS)


@pytest.mark.skipif(find_ur_xacro() is None, reason="ur_description is not installed")
def test_the_ur5e_chain_from_the_setup_assistant_fits_the_real_robot(tmp_path):
    model = load_robot(find_ur_xacro(), parse_xacro_args("name:=ur ur_type:=ur5e"))
    ur_joints = [j.name for j in model.movable_joints]
    pkg = write_package(tmp_path / "ws", robot="ur", base="base_link", tip="tool0", joints=ur_joints)
    checks = check_config_package(pkg, model)
    assert not [c for c in checks if c.level in (ERROR, WARNING)], titles(checks)


# ---- the mistakes we made ----------------------------------------------------------------------------
def test_missing_acceleration_limits_are_an_error_that_names_the_joints(arm6, tmp_path):
    checks = check_config_package(write_package(tmp_path / "ws", accel=False), arm6)
    bad = [c for c in checks if c.level == ERROR]
    assert len(bad) == 1 and all(j in bad[0].title for j in JOINTS)
    assert "has_acceleration_limits: true" in bad[0].detail


def test_acceleration_limits_checked_even_without_a_robot_loaded(tmp_path):
    checks = check_config_package(write_package(tmp_path / "ws", accel=False), None)
    assert "No acceleration limit" in titles(checks, ERROR)


def test_not_built_is_an_error_with_the_command_to_run(arm6, tmp_path):
    checks = check_config_package(write_package(tmp_path / "ws", built=False), arm6)
    bad = [c for c in checks if c.level == ERROR]
    assert "has not been built" in bad[0].title and "colcon build --symlink-install" in bad[0].detail


def test_config_edited_after_a_normal_build_is_a_warning_but_not_after_a_symlink_build(arm6, tmp_path):
    plain = write_package(tmp_path / "plain")
    assert "changed since" not in titles(check_config_package(plain, arm6))
    (plain.path / "config" / "joint_limits.yaml").write_text("joint_limits: {}\n")
    assert "Config files changed since the last build" in titles(check_config_package(plain, arm6), WARNING)
    linked = write_package(tmp_path / "linked", symlink=True)
    (linked.path / "config" / "joint_limits.yaml").write_text("joint_limits: {}\n")
    assert "changed since" not in titles(check_config_package(linked, arm6))


def test_joints_outside_the_group_and_a_wrong_robot(arm6, tmp_path):
    short = check_config_package(write_package(tmp_path / "a", base="base", tip="l3"), arm6)
    assert "Joints in no planning group: j4, j5, j6" in titles(short, WARNING)
    wrong = check_config_package(write_package(tmp_path / "b", base="base", tip="gripper"), arm6)
    assert "does not fit the loaded robot" in titles(wrong, ERROR)
    renamed = check_config_package(write_package(tmp_path / "c", robot="other"), arm6)
    assert "Robot name differs" in titles(renamed, WARNING)


def test_no_controllers_or_controllers_missing_joints_are_errors(arm6, tmp_path):
    none = check_config_package(write_package(tmp_path / "a", controllers=False), arm6)
    assert "no controller" in titles(none, ERROR)
    partial = write_package(tmp_path / "b")
    (partial.path / "config" / "moveit_controllers.yaml").write_text(
        "moveit_simple_controller_manager:\n  controller_names: [jtc]\n  jtc:\n    joints: [j1, j2]\n")
    assert "No controller moves: j3, j4, j5, j6" in titles(check_config_package(partial, arm6), ERROR)


def test_missing_solver_launch_file_and_srdf(arm6, tmp_path):
    assert "No kinematics solver for group(s): arm" in titles(
        check_config_package(write_package(tmp_path / "a", solver="empty"), arm6), WARNING)
    assert "kinematics.yaml is missing" in titles(
        check_config_package(write_package(tmp_path / "a2", solver=False), arm6), WARNING)
    assert "Only move_group.launch.py" in titles(
        check_config_package(write_package(tmp_path / "b", launch="move_group.launch.py"), arm6), WARNING)
    nolaunch = write_package(tmp_path / "c", launch=None)
    assert "No launch file" in titles(check_config_package(nolaunch, arm6), ERROR)
    nosrdf = write_package(tmp_path / "d")
    next((nosrdf.path / "config").glob("*.srdf")).unlink()
    assert "No .srdf file" in titles(check_config_package(nosrdf, arm6), ERROR)
    broken = write_package(tmp_path / "e")
    next((broken.path / "config").glob("*.srdf")).write_text("<robot><oops></robot>")
    assert "broken" in titles(check_config_package(broken, arm6), ERROR)


def test_a_broken_yaml_file_is_reported_not_a_crash(arm6, tmp_path):
    pkg = write_package(tmp_path / "ws")
    (pkg.path / "config" / "joint_limits.yaml").write_text("joint_limits: [unclosed\n")
    checks = check_config_package(pkg, arm6)
    assert "cannot be read" in titles(checks, WARNING)


# ---- the computer itself ---------------------------------------------------------------------------------
def fake_ros(root: Path, distro="jazzy", moveit=True):
    (root / distro).mkdir(parents=True)
    (root / distro / "setup.bash").write_text("# ros")
    if moveit:
        (root / distro / "share" / "moveit_ros_move_group").mkdir(parents=True)
    return root


def env_checks(tmp_path, **kw):
    kw.setdefault("which", lambda name: "/usr/bin/" + name)
    kw.setdefault("env", {})
    kw.setdefault("proc_root", tmp_path / "no-proc")
    return check_environment(platform="linux", **kw)


def test_environment_ok(tmp_path):
    checks = env_checks(tmp_path, ros_root=fake_ros(tmp_path / "ros"))
    assert not [c for c in checks if c.level != OK], titles(checks)


def test_environment_problems(tmp_path):
    assert "ROS 2 not found" in titles(env_checks(tmp_path, ros_root=tmp_path / "empty"), ERROR)
    no_moveit = env_checks(tmp_path, ros_root=fake_ros(tmp_path / "r1", moveit=False))
    assert "MoveIt 2 is not installed" in titles(no_moveit, ERROR)
    assert "sudo apt install ros-jazzy-moveit" in [c.detail for c in no_moveit if c.level == ERROR][0]
    other = env_checks(tmp_path, ros_root=fake_ros(tmp_path / "r2", distro="humble"))
    assert "humble" in titles(other, WARNING)
    windows = check_environment(platform="win32")
    assert has_errors(windows) and "Linux" in windows[0].title
    assert "bash" in titles(env_checks(tmp_path, ros_root=fake_ros(tmp_path / "r3"), which=lambda n: None), ERROR)


def test_ros_distro_choice(tmp_path):
    root = fake_ros(tmp_path / "ros", "humble")
    fake_ros(root, "jazzy")
    assert find_ros_install({}, root)[0] == "jazzy"                      # the team's version wins
    assert find_ros_install({"ROS_DISTRO": "humble"}, root)[0] == "humble"   # unless the shell says otherwise


def test_detects_a_moveit_started_somewhere_else(tmp_path):
    proc = tmp_path / "proc"
    for pid, cmd in ((4001, "/opt/ros/jazzy/lib/moveit_ros_move_group/move_group\0--ros-args"), (4002, "bash\0-l")):
        (proc / str(pid)).mkdir(parents=True)
        (proc / str(pid) / "cmdline").write_bytes(cmd.encode())
    (proc / "self").mkdir()
    assert other_moveit_running(proc) == [4001]
    assert "already running" in titles(env_checks(tmp_path, ros_root=fake_ros(tmp_path / "ros"), proc_root=proc), WARNING)
    # one that belongs to our own process group is not "somewhere else"
    (proc / str(os.getpid())).mkdir()
    (proc / str(os.getpid()) / "cmdline").write_bytes(b"/x/moveit_ros_move_group/move_group")
    assert other_moveit_running(proc, own_groups=(os.getpgrp(),)) == [4001]


# ---- launching -------------------------------------------------------------------------------------------
def test_launch_plan_runs_the_right_command(tmp_path):
    ros = tmp_path / "my ros"                       # a space in the path must not break anything
    (ros / "bin").mkdir(parents=True)
    (ros / "setup.bash").write_text(f'export PATH="{ros}/bin:$PATH"\n')
    (ros / "bin" / "ros2").write_text('#!/bin/bash\necho "ARGS: $@"\n')
    (ros / "bin" / "ros2").chmod(0o755)
    pkg = write_package(tmp_path / "ws")
    (tmp_path / "ws" / "install" / "setup.bash").write_text('export FROM_WORKSPACE=yes\n')
    plan = build_launch_plan(pkg, ros, "use_sim_time:=true 'name:=a b'")
    assert plan.display == "ros2 launch arm_moveit_config demo.launch.py use_sim_time:=true 'name:=a b'"
    out = subprocess.run([plan.program, *plan.args], capture_output=True, text=True, timeout=20).stdout
    assert out.strip() == "ARGS: launch arm_moveit_config demo.launch.py use_sim_time:=true name:=a b"


def test_launch_plan_errors(tmp_path):
    with pytest.raises(ValueError, match="quotes"):
        parse_extra_args("name:='unclosed")
    pkg = write_package(tmp_path / "ws", launch=None)
    with pytest.raises(ValueError, match="no launch file"):
        build_launch_plan(pkg, tmp_path)


def test_monitor_spots_ready_and_the_problems_we_met():
    m = LaunchMonitor()
    assert m.feed("[move_group-3] [INFO] [1.0] [move_group]: Loading planning pipeline") == []
    assert not m.ready
    m.feed("[move_group-3] [INFO] [1.0] [move_group]: You can start planning now!")
    assert m.ready
    new = m.feed("[ERROR] [move_group.moveit.moveit.core.time_optimal_trajectory_generation]: No acceleration limit "
                 "was defined for joint shoulder_pan_joint! You have to define acceleration limits")
    assert len(new) == 1 and "joint_limits.yaml" in new[0]
    assert m.feed("No acceleration limit was defined for joint elbow_joint") == []      # told once, not 6 times
    # normal start-up lines must NOT cause a hint (this one wrongly did, in real use)
    assert m.feed("[move_group-3] [INFO] [simple_controller_manager]: Returned 0 controllers in list") == []
    assert "controllers" in m.feed("Unable to identify any set of controllers that can actuate")[0]
    assert "sdformat-vendor" in m.feed("Failed to load library libsdformat_urdf_plugin.so ... libsdformat14.so.14: cannot open")[0]
    assert "colcon build" in m.feed("[ERROR] Package 'ur5e_moveit_config' not found, searching: []")[0]


def test_log_line_classes_and_noise():
    assert classify_line("[ros2_control_node-1] [WARN] [1.0] [controller_manager]: Overrun detected!") == "warning"
    assert classify_line("[move_group-2] [ERROR] [1.0] x") == "error"
    assert classify_line("[rviz2-4] [INFO] [1.0] x") == "info"
    assert is_noise("[WARN] [controller_manager]: Overrun detected! The controller manager missed its desired rate")
    assert is_noise("[WARN] [robot_state_publisher]: Moved backwards in time, re-publishing joint transforms!")
    assert not is_noise("[ERROR] [move_group]: No acceleration limit was defined")
