"""Is this computer able to run MoveIt at all? (ROS 2 installed, MoveIt installed, nothing else running)."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from core.moveit.checks import ERROR, INFO, OK, WARNING, Check

EXPECTED_DISTRO = "jazzy"          # what the team uses (Ubuntu 24.04)
MOVE_GROUP_MARK = "moveit_ros_move_group/move_group"


def find_ros_install(env=None, ros_root: Path = Path("/opt/ros")):
    """(distro, folder) of the ROS 2 install, or (None, None). Prefers $ROS_DISTRO, then jazzy, then the newest."""
    env = os.environ if env is None else env
    distro = env.get("ROS_DISTRO")
    if distro and (ros_root / distro / "setup.bash").is_file():
        return distro, ros_root / distro
    found = sorted(p.parent for p in ros_root.glob("*/setup.bash")) if ros_root.is_dir() else []
    if not found:
        return None, None
    chosen = next((p for p in found if p.name == EXPECTED_DISTRO), found[-1])
    return chosen.name, chosen


def other_moveit_running(proc_root: Path = Path("/proc"), own_groups=()) -> list[int]:
    """Process ids of MoveIt `move_group` programs that were NOT started by this app."""
    found = []
    if not proc_root.is_dir():
        return found
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().decode("utf-8", "replace")
        except OSError:
            continue
        if MOVE_GROUP_MARK not in cmdline:
            continue
        pid = int(entry.name)
        try:
            if os.getpgid(pid) in own_groups:
                continue
        except OSError:
            pass
        found.append(pid)
    return found


def check_environment(env=None, ros_root: Path = Path("/opt/ros"), proc_root: Path = Path("/proc"),
                      platform: str | None = None, which=shutil.which, own_groups=()) -> list[Check]:
    platform = sys.platform if platform is None else platform
    checks: list[Check] = []
    if not platform.startswith("linux"):
        return [Check(ERROR, "MoveIt only runs on Linux",
                      "On Windows, run this app inside WSL (Ubuntu 24.04). The Local backend still works here.")]

    distro, folder = find_ros_install(env, ros_root)
    if folder is None:
        return [Check(ERROR, "ROS 2 not found",
                      f"There is no ROS 2 under {ros_root}. Install ROS 2 Jazzy first (Step 2 of the task list).")]
    checks.append(Check(OK, f"ROS 2 {distro} found", str(folder)))
    if distro != EXPECTED_DISTRO:
        checks.append(Check(WARNING, f"ROS 2 {distro} found, the team uses {EXPECTED_DISTRO}",
                            "It may still work, but the lab robot setup was made for Jazzy."))

    if (folder / "share" / "moveit_ros_move_group").is_dir():
        checks.append(Check(OK, "MoveIt 2 is installed"))
    else:
        checks.append(Check(ERROR, "MoveIt 2 is not installed",
                            f"Run:  sudo apt install ros-{distro}-moveit"))

    if not (which("setsid") and which("bash")):
        checks.append(Check(ERROR, "Needs the programs 'bash' and 'setsid'", "Both come with every normal Ubuntu."))

    running = other_moveit_running(proc_root, own_groups)
    if running:
        checks.append(Check(WARNING, "MoveIt is already running outside this app",
                            "Two MoveIt copies get in each other's way. Close the other terminal windows that "
                            f"run MoveIt first (process id {', '.join(map(str, running))})."))
    return checks
