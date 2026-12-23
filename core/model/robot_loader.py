"""Load a robot description (URDF / XML / Xacro), find its meshes and check it in plain words."""
from __future__ import annotations

import contextlib
import io
import os
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np
import trimesh
import yourdfpy
from xacrodoc import XacroDoc, packages

ROBOT_SUFFIXES = (".urdf", ".xacro", ".xml")
EXPECTED_DOF = 6
MOVABLE_TYPES = ("revolute", "prismatic", "continuous")
DEFAULT_COLOR = "#c9d1dc"
TOO_BIG_M = 10.0
TOO_SMALL_M = 0.05


class RobotLoadError(Exception):
    """Raised with a message that is safe to show to the user."""


@dataclass
class Issue:
    level: str  # "error", "warning" or "info"
    text: str


@dataclass
class JointInfo:
    name: str
    type: str
    parent: str
    child: str
    axis: tuple
    lower: float | None
    upper: float | None
    velocity: float | None
    effort: float | None
    movable: bool
    mimic: bool

    def text(self) -> str:
        lines = [
            f"Joint:     {self.name}",
            f"Type:      {self.type}" + ("  (mimic: follows another joint)" if self.mimic else ""),
            f"Moves:     {self.parent} -> {self.child}",
            f"Axis:      {self.axis[0]:.3f}, {self.axis[1]:.3f}, {self.axis[2]:.3f}",
        ]
        if self.lower is not None and self.upper is not None:
            unit = "m" if self.type == "prismatic" else "rad"
            lines.append(f"Limits:    {self.lower:.4f} to {self.upper:.4f} {unit}")
            if self.type != "prismatic":
                lines.append(f"           ({np.degrees(self.lower):.1f} to {np.degrees(self.upper):.1f} degrees)")
        elif self.movable:
            lines.append("Limits:    none (turns without end)")
        if self.velocity is not None:
            lines.append(f"Max speed: {self.velocity:.3f}")
        if self.effort is not None:
            lines.append(f"Max force: {self.effort:.1f}")
        return "\n".join(lines)


@dataclass
class VisualPiece:
    link: str
    mesh: trimesh.Trimesh  # in the link's frame, in metres
    color: str


def parse_xacro_args(text: str) -> dict:
    """'name:=ur ur_type:=ur5e'  ->  {'name': 'ur', 'ur_type': 'ur5e'}"""
    args = {}
    try:
        tokens = shlex.split(text)
    except ValueError as err:
        raise RobotLoadError(f"Could not read the arguments: {err}") from err
    for token in tokens:
        key, sep, value = token.partition(":=")
        if not sep or not key:
            raise RobotLoadError(f"'{token}' is not in the form name:=value")
        args[key] = value
    return args


def _local_path(filename: str, base_dir: Path) -> Path:
    if filename.startswith("file://"):
        return Path(unquote(urlparse(filename).path))
    p = Path(filename)
    return p if p.is_absolute() else base_dir / p


def _hex(rgba) -> str:
    r, g, b = (int(round(float(c) * 255)) for c in list(rgba)[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


class RobotModel:
    def __init__(self, name, source_path, xacro_args, urdf, joints, pieces, issues):
        self.name = name
        self.source_path = source_path
        self.xacro_args = xacro_args
        self.base_link: str = urdf.base_link
        self.links: list[str] = list(urdf.link_map)
        self.joints: list[JointInfo] = joints
        self.pieces: list[VisualPiece] = pieces
        self.issues: list[Issue] = issues
        self._urdf = urdf
        self.bounds_m = self._bounds(self.link_transforms())

    # ---- structure --------------------------------------------------
    @property
    def movable_joints(self) -> list[JointInfo]:
        by_name = {j.name: j for j in self.joints}
        return [by_name[n] for n in self._urdf.actuated_joint_names if not by_name[n].mimic]

    @property
    def tip_links(self) -> list[str]:
        parents = {j.parent for j in self.joints}
        return [link for link in self.links if link not in parents]

    def zero_config(self) -> dict[str, float]:
        return {j.name: 0.0 for j in self.movable_joints}

    # ---- kinematics (from yourdfpy) ---------------------------------
    def link_transforms(self, cfg: dict[str, float] | None = None) -> dict[str, np.ndarray]:
        """4x4 pose of every link in the base frame, for the given joint values (radians / metres)."""
        values = self.zero_config()
        values.update(cfg or {})
        self._urdf.update_cfg(np.array([values.get(n, 0.0) for n in self._urdf.actuated_joint_names]))
        return {link: np.array(self._urdf.get_transform(link, self.base_link)) for link in self.links}

    def _bounds(self, transforms) -> tuple | None:
        pts = []
        for piece in self.pieces:
            lo, hi = piece.mesh.bounds
            corners = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            pts.append((transforms[piece.link] @ corners.T).T[:, :3])
        if not pts:
            return None
        allp = np.vstack(pts)
        return tuple(float(v) for v in np.concatenate([allp.min(axis=0), allp.max(axis=0)]))

    # ---- text for the Properties panel ------------------------------
    def summary_text(self) -> str:
        kind = Path(self.source_path).suffix.lower().lstrip(".") or "file"
        args = "  ".join(f"{k}:={v}" for k, v in self.xacro_args.items())
        movable = len(self.movable_joints)
        lines = [
            f"Robot:      {self.name}",
            f"File:       {Path(self.source_path).name} ({kind}{', ' + args if args else ''})",
            f"Base link:  {self.base_link}",
            f"Links:      {len(self.links)}",
            f"Joints:     {len(self.joints)} ({movable} can move)",
            f"Tip link:   {', '.join(self.tip_links)}",
        ]
        if self.bounds_m:
            b = self.bounds_m
            lines.append(f"Size (m):   {b[3]-b[0]:.3f} x {b[4]-b[1]:.3f} x {b[5]-b[2]:.3f}  (at zero pose)")
        lines += ["", "Movable joints:"]
        for j in self.movable_joints:
            if j.lower is None:
                rng = "no limits"
            elif j.type == "prismatic":
                rng = f"{j.lower:.3f} to {j.upper:.3f} m"
            else:
                rng = f"{np.degrees(j.lower):.0f} to {np.degrees(j.upper):.0f} deg"
            lines.append(f"  {j.name:<20} {rng}")
        errors = sum(i.level == "error" for i in self.issues)
        warns = sum(i.level == "warning" for i in self.issues)
        lines += ["", f"Checks: {errors} error(s), {warns} warning(s)"]
        for issue in self.issues:
            tag = {"error": "[ERROR]", "warning": "[warning]", "info": "[info]"}[issue.level]
            lines.append(f"  {tag} {issue.text}")
        return "\n".join(lines)


@contextlib.contextmanager
def _working_in(folder: Path):
    """Xacro finds files named like  filename="other.xacro"  relative to the folder it is working in.
    The app can be started from anywhere, so step into the robot file's own folder while it expands."""
    before = os.getcwd()
    os.chdir(folder)
    try:
        yield
    finally:
        os.chdir(before)


def load_robot(path: str, xacro_args: dict | None = None, package_dirs: list[str] | None = None) -> RobotModel:
    """Read a URDF, XML or Xacro file, find its meshes and run the checks."""
    p = Path(path).resolve() if Path(path).is_file() else Path(path)
    xacro_args = dict(xacro_args or {})
    if not p.is_file():
        raise RobotLoadError(f"The file was not found:\n{p}")
    if p.suffix.lower() not in ROBOT_SUFFIXES:
        raise RobotLoadError(f"{p.name} is not a URDF, XML or Xacro file.")

    # 1. Expand Xacro (plain URDF passes straight through) and resolve package:// paths.
    packages.reset()
    for folder in package_dirs or []:
        if Path(folder).is_dir():
            packages.look_in([folder])
    try:
        with _working_in(p.parent):
            doc = XacroDoc.from_file(str(p), subargs=dict(xacro_args))  # copy: xacrodoc adds defaults to it
            xml = doc.to_urdf_string()
    except Exception as err:
        text = str(err)
        if "Package not found" in text:
            name = text.split("Package not found:")[-1].strip().split()[0] if ":" in text else "?"
            raise RobotLoadError(
                f"The robot needs the ROS package '{name}', but it was not found.\n\n"
                f"Fix: use File > Add package folder... and choose the folder that CONTAINS '{name}' "
                "(for example /opt/ros/jazzy/share)."
            ) from err
        hint = ""
        if p.suffix.lower() == ".xacro":
            hint = "\n\nIf this Xacro needs arguments, give them like  name:=value  (for example ur_type:=ur5e)."
        raise RobotLoadError(f"Could not read {p.name}.\n\n{type(err).__name__}: {text[:400]}{hint}") from err

    # 2. Parse the robot (no meshes yet).
    try:
        urdf = yourdfpy.URDF.load(io.StringIO(xml), build_scene_graph=True, load_meshes=False,
                                  load_collision_meshes=False, build_collision_scene_graph=False)
    except Exception as err:
        raise RobotLoadError(f"{p.name} is not a valid robot description.\n\n{type(err).__name__}: {str(err)[:400]}") from err
    if not urdf.robot.links:
        raise RobotLoadError(f"{p.name} has no links, so there is no robot in it.")

    issues: list[Issue] = []
    joints = _read_joints(urdf, issues)
    pieces = _load_visuals(urdf, p.parent, issues)
    model = RobotModel(urdf.robot.name or p.stem, str(p), xacro_args, urdf, joints, pieces, issues)
    _check(model)
    return model


def _read_joints(urdf, issues) -> list[JointInfo]:
    out = []
    for j in urdf.robot.joints:
        lim = j.limit
        lower = getattr(lim, "lower", None) if lim is not None else None
        upper = getattr(lim, "upper", None) if lim is not None else None
        axis = tuple(float(v) for v in (j.axis if j.axis is not None else (1.0, 0.0, 0.0)))
        movable = j.type in MOVABLE_TYPES
        info = JointInfo(
            name=j.name, type=j.type, parent=j.parent, child=j.child, axis=axis,
            lower=None if lower is None else float(lower), upper=None if upper is None else float(upper),
            velocity=None if lim is None or lim.velocity is None else float(lim.velocity),
            effort=None if lim is None or lim.effort is None else float(lim.effort),
            movable=movable, mimic=j.mimic is not None)
        if j.type in ("revolute", "prismatic"):
            if info.lower is None or info.upper is None:
                issues.append(Issue("error", f"Joint '{j.name}' is {j.type} but has no lower/upper limit."))
            elif info.lower >= info.upper:
                issues.append(Issue("error", f"Joint '{j.name}' has lower limit {info.lower:.3f} >= upper limit {info.upper:.3f}."))
        if j.type in ("floating", "planar"):
            issues.append(Issue("warning", f"Joint '{j.name}' is {j.type}; the sliders cannot move this kind of joint."))
        if movable and np.linalg.norm(axis) < 1e-9:
            issues.append(Issue("error", f"Joint '{j.name}' has a zero axis."))
        out.append(info)
    return out


def _load_visuals(urdf, base_dir: Path, issues) -> list[VisualPiece]:
    materials = {m.name: m for m in urdf.robot.materials if m.name}
    pieces, missing, unreadable = [], [], []
    for link in urdf.robot.links:
        for vis in link.visuals:
            geom = vis.geometry
            color = DEFAULT_COLOR
            mat = vis.material
            if mat is not None:
                if mat.color is None and mat.name in materials:
                    mat = materials[mat.name]
                if mat.color is not None and mat.color.rgba is not None:
                    color = _hex(mat.color.rgba)
            mesh = None
            if geom.mesh is not None:
                file = _local_path(geom.mesh.filename, base_dir)
                if not file.is_file():
                    missing.append(f"{link.name}: {file}")
                    continue
                try:
                    mesh = trimesh.load(file, force="mesh")
                    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
                        raise ValueError("no triangles")
                    mesh = mesh.copy()
                    if geom.mesh.scale is not None:
                        mesh.apply_scale(np.asarray(geom.mesh.scale, dtype=float))
                except Exception as err:
                    unreadable.append(f"{link.name}: {file.name} ({err})")
                    continue
            elif geom.box is not None:
                mesh = trimesh.creation.box(extents=np.asarray(geom.box.size, dtype=float))
            elif geom.cylinder is not None:
                mesh = trimesh.creation.cylinder(radius=float(geom.cylinder.radius), height=float(geom.cylinder.length))
            elif geom.sphere is not None:
                mesh = trimesh.creation.icosphere(radius=float(geom.sphere.radius))
            if mesh is None:
                continue
            if vis.origin is not None:
                mesh.apply_transform(np.asarray(vis.origin, dtype=float))
            pieces.append(VisualPiece(link.name, mesh, color))
    if missing:
        shown = "; ".join(missing[:3]) + (f"; and {len(missing) - 3} more" if len(missing) > 3 else "")
        issues.append(Issue("warning", f"{len(missing)} mesh file(s) not found, so those parts are not drawn: {shown}"))
    if unreadable:
        issues.append(Issue("warning", f"{len(unreadable)} mesh file(s) could not be read: " + "; ".join(unreadable[:3])))
    return pieces


def _check(model: RobotModel) -> None:
    issues = model.issues
    roots = [link for link in model.links if link not in {j.child for j in model.joints}]
    if len(roots) > 1:
        issues.append(Issue("error", f"The robot has {len(roots)} separate pieces (roots: {', '.join(roots)}). Some links are not connected."))
    n = len(model.movable_joints)
    if n != EXPECTED_DOF:
        issues.append(Issue("warning", f"This robot has {n} movable joints. This project expects {EXPECTED_DOF}."))
    else:
        issues.append(Issue("info", f"{n} movable joints, as expected."))
    if any(j.type == "continuous" for j in model.joints):
        issues.append(Issue("info", "Some joints are 'continuous' (no limits). Sliders will use -180 to +180 degrees."))
    if any(j.mimic for j in model.joints):
        issues.append(Issue("info", "Some joints are 'mimic' joints. They follow another joint and get no slider."))
    if not model.pieces:
        issues.append(Issue("warning", "No drawable shapes were found, so the 3D view will be empty."))
    b = model.bounds_m
    if b:
        biggest = max(b[3] - b[0], b[4] - b[1], b[5] - b[2])
        if biggest > TOO_BIG_M:
            issues.append(Issue("warning", f"The robot is {biggest:.1f} m across at zero pose. A mesh scale or unit may be wrong (URDF uses metres)."))
        elif biggest < TOO_SMALL_M:
            issues.append(Issue("warning", f"The robot is only {biggest * 1000:.1f} mm across at zero pose. A mesh scale or unit may be wrong (URDF uses metres)."))
