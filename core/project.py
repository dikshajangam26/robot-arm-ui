"""Save and load a work session: which robot, the waypoints, the obstacles and the Go to point target.
A plain JSON file, so it can be read and fixed by hand. No Qt and no ROS in here."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from core.path import PathError, Waypoint
from core.scene import Obstacle, SceneError

FORMAT = "robot-arm-ui-project"
VERSION = 1
SUFFIX = ".rauproj.json"


class ProjectError(Exception):
    pass


@dataclass
class Project:
    robot_path: str | None = None
    robot_args: dict = field(default_factory=dict)
    waypoints: list = field(default_factory=list)       # list[Waypoint]
    obstacles: list = field(default_factory=list)       # list[Obstacle]
    goto_point_m: tuple | None = None
    loop: bool = False
    straight: bool = False

    def to_dict(self) -> dict:
        return {
            "format": FORMAT, "version": VERSION,
            "robot": {"path": self.robot_path, "args": dict(self.robot_args)} if self.robot_path else None,
            "waypoints": [w.to_dict() for w in self.waypoints],
            "obstacles": [o.to_dict() for o in self.obstacles],
            "goto_point_m": list(self.goto_point_m) if self.goto_point_m else None,
            "path_options": {"loop": self.loop, "straight": self.straight},
        }

    @staticmethod
    def from_dict(d) -> "Project":
        if not isinstance(d, dict) or d.get("format") != FORMAT:
            raise ProjectError("This is not a Robot Arm UI project file.")
        version = d.get("version")
        if not isinstance(version, int) or version > VERSION:
            raise ProjectError(f"This project was saved by a newer version of the app (file version {version}).")
        try:
            robot = d.get("robot") or {}
            point = d.get("goto_point_m")
            if point is not None:
                point = tuple(float(v) for v in point)
                if len(point) != 3 or not all(math.isfinite(v) for v in point):
                    raise ProjectError("The saved target point has to be three numbers.")
            options = d.get("path_options") or {}
            return Project(
                robot_path=robot.get("path"), robot_args=dict(robot.get("args") or {}),
                waypoints=[Waypoint.from_dict(w) for w in d.get("waypoints", [])],
                obstacles=[Obstacle.from_dict(o) for o in d.get("obstacles", [])],
                goto_point_m=point, loop=bool(options.get("loop", False)), straight=bool(options.get("straight", False)))
        except (PathError, SceneError) as err:
            raise ProjectError(str(err)) from err
        except (TypeError, ValueError, AttributeError) as err:
            raise ProjectError(f"The project file is damaged ({err}).") from err


def save_project(path: str, project: Project) -> None:
    target = Path(path)
    tmp = target.with_name(target.name + ".tmp")
    try:
        tmp.write_text(json.dumps(project.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(target)            # never leave half a file behind
    except OSError as err:
        raise ProjectError(f"Could not save the project: {err}") from err


def load_project(path: str) -> Project:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as err:
        raise ProjectError(f"Could not read the file: {err}") from err
    except json.JSONDecodeError as err:
        raise ProjectError(f"The file is not valid JSON ({err}).") from err
    return Project.from_dict(data)
