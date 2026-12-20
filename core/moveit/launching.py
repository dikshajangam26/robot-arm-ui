"""Build the command that starts MoveIt, and understand what it prints."""
from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

from core.moveit.config_package import ConfigPackage

READY_TEXT = "You can start planning now!"

# lines that flood the log and mean nothing on WSL (the computer is just a little late)
NOISE = ("Overrun detected!", "Overrun might occur", "Moved backwards in time")

# (pattern in the log, what to tell the person). Every one of these happened while setting MoveIt up.
KNOWN_PROBLEMS = [
    (re.compile(r"No acceleration limit was defined"),
     "A joint has no acceleration limit. In the config package open config/joint_limits.yaml and set "
     "has_acceleration_limits: true and max_acceleration to 3.0 for every joint, then Start again."),
    (re.compile(r"Unable to identify any set of controllers"),
     "MoveIt was asked to move before the controllers had loaded. Wait for 'You can start planning now!' "
     "in the log, then try again. If it keeps happening, check config/moveit_controllers.yaml."),
    (re.compile(r"libsdformat\d*\.so"),
     "A ROS library is missing. Close this app and open it again from a NEW terminal window. "
     "If it still happens:  sudo apt install ros-jazzy-sdformat-vendor"),
    (re.compile(r"Package '([^']+)' not found"),
     "ROS cannot find the MoveIt config package. Build it first:  cd <workspace> && colcon build --symlink-install"),
    (re.compile(r"Failed to load library|cannot open shared object file"),
     "A ROS library could not be loaded. Open the app from a fresh terminal, or reinstall the missing package."),
    (re.compile(r"process has died"),
     "A ROS program crashed. The real error is a few lines above this one."),
]


def classify_line(line: str) -> str:
    if "[ERROR]" in line or "[FATAL]" in line or "Traceback" in line:
        return "error"
    if "[WARN]" in line:
        return "warning"
    return "info"


def is_noise(line: str) -> bool:
    return any(text in line for text in NOISE)


def parse_extra_args(text: str) -> list[str]:
    try:
        return shlex.split(text)
    except ValueError as err:
        raise ValueError(f"The extra launch arguments are not valid ({err}). Check the quotes.") from err


@dataclass
class LaunchPlan:
    package: str
    launch_file: str
    program: str
    args: list[str]
    display: str      # what a person would type in a terminal


def build_launch_plan(pkg: ConfigPackage, ros_folder: Path, extra_args: str = "") -> LaunchPlan:
    """`setsid bash -c 'source ROS && source workspace && exec ros2 launch ...'`.

    setsid gives MoveIt its own process group so that Stop can end RViz, move_group and the rest together.
    Sourcing here means the app does not depend on how the terminal it was started from was set up.
    """
    launch_file = pkg.launch_file()
    if launch_file is None:
        raise ValueError(f"{pkg.name} has no launch file.")
    extra = parse_extra_args(extra_args)
    launch = ["ros2", "launch", pkg.name, launch_file, *extra]
    sources = [f"source {shlex.quote(str(ros_folder / 'setup.bash'))}"]
    if pkg.workspace_setup is not None:
        sources.append(f"source {shlex.quote(str(pkg.workspace_setup))}")
    script = " && ".join(sources + ["exec " + shlex.join(launch)])
    return LaunchPlan(pkg.name, launch_file, "setsid", ["bash", "-c", script], shlex.join(launch))


@dataclass
class LaunchMonitor:
    """Reads the log line by line: is MoveIt ready, and does a line match a known problem?"""
    ready: bool = False
    hints: list[str] = field(default_factory=list)

    def feed(self, line: str) -> list[str]:
        """Returns the NEW hints this line caused (each hint is shown once per run)."""
        if READY_TEXT in line:
            self.ready = True
        new = []
        for pattern, hint in KNOWN_PROBLEMS:
            if pattern.search(line) and hint not in self.hints:
                self.hints.append(hint)
                new.append(hint)
        return new
