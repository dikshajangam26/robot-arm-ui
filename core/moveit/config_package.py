"""Find MoveIt config packages (made by the MoveIt Setup Assistant) and check them against the loaded robot.

The checks look for the mistakes we actually made while setting MoveIt up: a package that was never built,
config files edited after the last build, joints missing from the planning group, no acceleration limits,
no controller for the joints.
"""
from __future__ import annotations

import filecmp
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from core.kinematics.local import chain_joint_names
from core.moveit.checks import ERROR, INFO, OK, WARNING, Check

try:  # PyYAML comes with ROS; on a machine without ROS the YAML checks are skipped
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

LAUNCH_ORDER = ("demo.launch.py", "move_group.launch.py")


class ConfigError(Exception):
    """A config file is unreadable."""


@dataclass
class ConfigPackage:
    name: str
    path: Path                      # the folder that holds package.xml
    workspace: Path | None = None   # the colcon workspace (the folder with src/ and install/), if there is one

    @property
    def install_dir(self) -> Path | None:
        return self.workspace / "install" / self.name if self.workspace else None

    @property
    def workspace_setup(self) -> Path | None:
        return self.workspace / "install" / "setup.bash" if self.workspace else None

    @property
    def is_built(self) -> bool:
        return self.install_dir is None or (self.install_dir / "share" / self.name).is_dir()

    def launch_file(self) -> str | None:
        for name in LAUNCH_ORDER:
            if (self.path / "launch" / name).is_file():
                return name
        return None

    def srdf_files(self) -> list[Path]:
        return sorted((self.path / "config").glob("*.srdf"))

    def label(self) -> str:
        return f"{self.name}  ({self.path})"


# ---- finding packages --------------------------------------------------------------------------
def _package_name(folder: Path) -> str | None:
    try:
        return ET.parse(folder / "package.xml").getroot().findtext("name")
    except (OSError, ET.ParseError):
        return None


def _looks_like_moveit_config(folder: Path) -> bool:
    if not (folder / "package.xml").is_file():
        return False
    has_srdf = any((folder / "config").glob("*.srdf")) if (folder / "config").is_dir() else False
    has_launch = any((folder / "launch" / n).is_file() for n in LAUNCH_ORDER)
    return has_srdf and has_launch


def _make_package(folder: Path) -> ConfigPackage | None:
    name = _package_name(folder)
    if not name or not _looks_like_moveit_config(folder):
        return None
    workspace = folder.parent.parent if folder.parent.name == "src" else None
    return ConfigPackage(name, folder, workspace)


def find_config_packages(folders) -> list[ConfigPackage]:
    """Look in each folder: the folder itself may be a config package, or hold some (searched two levels down)."""
    found: dict[Path, ConfigPackage] = {}
    for raw in folders:
        base = Path(raw).expanduser()
        if not base.is_dir():
            continue
        candidates = [base]
        for child in sorted(base.iterdir()):
            if child.is_dir() and not child.name.startswith("."):
                candidates.append(child)
                candidates.extend(g for g in sorted(child.iterdir()) if g.is_dir() and not g.name.startswith("."))
        for folder in candidates:
            pkg = _make_package(folder)
            if pkg:
                found[folder.resolve()] = pkg
    return sorted(found.values(), key=lambda p: p.name)


# ---- the SRDF (the file that says which joints form the planning group) -----------------------------
@dataclass
class SrdfGroup:
    name: str
    chains: list[tuple[str, str]] = field(default_factory=list)   # (base link, tip link)
    joints: list[str] = field(default_factory=list)
    subgroups: list[str] = field(default_factory=list)


@dataclass
class Srdf:
    robot_name: str
    groups: dict[str, SrdfGroup]


def parse_srdf(path: Path) -> Srdf:
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as err:
        raise ConfigError(f"{path.name} cannot be read: {err}") from err
    groups = {}
    for g in root.findall("group"):
        group = SrdfGroup(g.get("name", ""))
        group.chains = [(c.get("base_link", ""), c.get("tip_link", "")) for c in g.findall("chain")]
        group.joints = [j.get("name", "") for j in g.findall("joint")]
        group.subgroups = [s.get("name", "") for s in g.findall("group")]
        groups[group.name] = group
    return Srdf(root.get("name", ""), groups)


def _chain_joints(model, base: str, tip: str):
    """Joints between two links of the robot, or None when `tip` is not further out than `base`."""
    if base not in model.links or tip not in model.links:
        return None
    upto_tip, upto_base = chain_joint_names(model, tip), chain_joint_names(model, base)
    if upto_tip[:len(upto_base)] != upto_base:
        return None
    return upto_tip[len(upto_base):]


def group_joint_names(srdf: Srdf, group: str, model, _seen=None) -> set[str]:
    """Every MOVABLE joint of the group (through chains, listed joints and sub-groups).

    A chain also passes fixed joints (a tool flange, say). They never move, so they need no limits or controller.
    """
    top = _seen is None
    _seen = set() if _seen is None else _seen
    if group in _seen or group not in srdf.groups:
        return set()
    _seen.add(group)
    g = srdf.groups[group]
    names = set(g.joints)
    for base, tip in g.chains:
        names.update(_chain_joints(model, base, tip) or [])
    for sub in g.subgroups:
        names |= group_joint_names(srdf, sub, model, _seen)
    if top:
        names &= {j.name for j in model.movable_joints}
    return names


# ---- the checks ------------------------------------------------------------------------------------
def best_group(srdf: Srdf, model) -> str | None:
    """The planning group that moves the most of this robot's joints (the first one if there is a tie)."""
    movable = {j.name for j in model.movable_joints}
    best, best_count = None, 0
    for name in srdf.groups:
        count = len(group_joint_names(srdf, name, model) & movable)
        if count > best_count:
            best, best_count = name, count
    return best


def _load_yaml(path: Path):
    """(data, problem). data is None when the file is missing, unreadable or PyYAML is not installed."""
    if yaml is None:
        return None, "PyYAML is not installed"
    if not path.is_file():
        return None, f"{path.name} is missing"
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as err:
        return None, f"{path.name} cannot be read ({err})"
    return (data if isinstance(data, dict) else {}), None


def _changed_since_build(pkg: ConfigPackage) -> list[str]:
    """Config files in src that differ from the installed copy (only when the build did not use symlinks)."""
    if pkg.install_dir is None or not pkg.is_built:
        return []
    changed = []
    for src in sorted((pkg.path / "config").glob("*")):
        installed = pkg.install_dir / "share" / pkg.name / "config" / src.name
        if src.is_file() and installed.is_file() and not installed.is_symlink() \
                and not filecmp.cmp(src, installed, shallow=False):
            changed.append(src.name)
    return changed


def check_config_package(pkg: ConfigPackage, model=None) -> list[Check]:
    checks: list[Check] = []

    # 1. built?
    if pkg.workspace is None:
        checks.append(Check(INFO, f"Package {pkg.name} is not inside a colcon workspace",
                            "It must already be installed with ROS for the Start button to work."))
    elif not pkg.is_built:
        checks.append(Check(ERROR, f"{pkg.name} has not been built yet",
                            f"Run:  cd {pkg.workspace} && colcon build --symlink-install"))
    elif pkg.workspace_setup is not None and not pkg.workspace_setup.is_file():
        checks.append(Check(ERROR, "The workspace has no install/setup.bash",
                            f"Run:  cd {pkg.workspace} && colcon build --symlink-install"))
    else:
        checks.append(Check(OK, f"{pkg.name} is built"))
    stale = _changed_since_build(pkg)
    if stale:
        checks.append(Check(WARNING, "Config files changed since the last build",
                            f"MoveIt still uses the old copies of: {', '.join(stale)}. "
                            f"Run:  cd {pkg.workspace} && colcon build --symlink-install  (after that, edits apply at once)."))

    # 2. launch file
    launch = pkg.launch_file()
    if launch == "demo.launch.py":
        checks.append(Check(OK, "demo.launch.py found", "Starts MoveIt, RViz and a simulated robot together."))
    elif launch:
        checks.append(Check(WARNING, "Only move_group.launch.py found (no demo.launch.py)",
                            "MoveIt will start, but a robot controller must already be running."))
    else:
        checks.append(Check(ERROR, "No launch file", "Expected launch/demo.launch.py in the package."))

    # 3. SRDF
    srdfs = pkg.srdf_files()
    if not srdfs:
        checks.append(Check(ERROR, "No .srdf file in config/", "Make one with the MoveIt Setup Assistant."))
        return checks
    try:
        srdf = parse_srdf(srdfs[0])
    except ConfigError as err:
        checks.append(Check(ERROR, "The .srdf file is broken", str(err)))
        return checks
    if not srdf.groups:
        checks.append(Check(ERROR, "The .srdf file has no planning group",
                            "Add a group in the Setup Assistant (Planning Groups), then generate the package again."))
        return checks
    checks.append(Check(OK, f"Planning group(s): {', '.join(srdf.groups)}"))

    # 4. against the loaded robot
    group_joints: dict[str, set[str]] = {}
    if model is None:
        checks.append(Check(INFO, "No robot loaded", "Open the robot (File > Open robot) to compare it with this config."))
    else:
        if srdf.robot_name and srdf.robot_name != model.name:
            checks.append(Check(WARNING, f"Robot name differs: config '{srdf.robot_name}', loaded robot '{model.name}'",
                                "Usually the config was made for a different robot file."))
        movable = {j.name for j in model.movable_joints}
        covered: set[str] = set()
        for name, g in srdf.groups.items():
            group_joints[name] = group_joint_names(srdf, name, model)
            for base, tip in g.chains:
                if _chain_joints(model, base, tip) is None:
                    checks.append(Check(ERROR, f"Group '{name}': chain {base} -> {tip} does not fit the loaded robot",
                                        "The links are missing or in the wrong order. Is this the right robot file?"))
            missing = sorted(j for j in g.joints if j not in {x.name for x in model.joints})
            if missing:
                checks.append(Check(ERROR, f"Group '{name}' uses joints the robot does not have: {', '.join(missing)}"))
            covered |= group_joints[name]
        outside = sorted(movable - covered)
        if outside:
            checks.append(Check(WARNING, f"Joints in no planning group: {', '.join(outside)}",
                                "MoveIt will not move these joints."))
        elif not any(c.level == ERROR for c in checks):
            checks.append(Check(OK, "Every movable joint is in a planning group"))

    # 5. YAML files
    config = pkg.path / "config"
    kin, problem = _load_yaml(config / "kinematics.yaml")
    if yaml is None:
        checks.append(Check(INFO, "YAML files not checked", "PyYAML is not installed (pip install pyyaml)."))
        return checks
    if kin is None:
        checks.append(Check(WARNING, f"Kinematics: {problem}", "Without it MoveIt cannot solve inverse kinematics."))
    else:
        no_solver = [g for g in srdf.groups if not (isinstance(kin.get(g), dict) and kin[g].get("kinematics_solver"))]
        if no_solver:
            checks.append(Check(WARNING, f"No kinematics solver for group(s): {', '.join(no_solver)}",
                                "Set the solver in the Setup Assistant (Planning Groups > Kin. Solver)."))
        else:
            checks.append(Check(OK, "Kinematics solver set"))

    limits, problem = _load_yaml(config / "joint_limits.yaml")
    joint_limits = (limits or {}).get("joint_limits", {}) if limits is not None else {}
    wanted = set().union(*group_joints.values()) if group_joints else set(joint_limits)
    if limits is None:
        checks.append(Check(WARNING, f"Joint limits: {problem}", "MoveIt needs acceleration limits to time the movement."))
    else:
        no_accel = sorted(
            j for j in wanted
            if not (isinstance(joint_limits.get(j), dict)
                    and joint_limits[j].get("has_acceleration_limits") is True
                    and float(joint_limits[j].get("max_acceleration") or 0) > 0))
        if no_accel:
            checks.append(Check(ERROR, f"No acceleration limit for: {', '.join(no_accel)}",
                                "In config/joint_limits.yaml set has_acceleration_limits: true and max_acceleration to "
                                "a number above 0 (for example 3.0) for each of these joints. Without it MoveIt plans "
                                "a path and then fails with 'No acceleration limit was defined'."))
        else:
            checks.append(Check(OK, "Acceleration limits set"))

    # 6. controllers
    mc, problem = _load_yaml(config / "moveit_controllers.yaml")
    manager = (mc or {}).get("moveit_simple_controller_manager", {}) if mc is not None else {}
    names = list(manager.get("controller_names") or []) if isinstance(manager, dict) else []
    if mc is None or not names:
        checks.append(Check(ERROR, "MoveIt has no controller to send movements to",
                            (problem or "controller_names is empty") +
                            ". In the Setup Assistant add one under 'MoveIt Controllers'."))
    else:
        cover: set[str] = set()
        for n in names:
            entry = manager.get(n)
            cover |= set(entry.get("joints") or []) if isinstance(entry, dict) else set()
        uncovered = sorted(set().union(*group_joints.values()) - cover) if group_joints else []
        if uncovered:
            checks.append(Check(ERROR, f"No controller moves: {', '.join(uncovered)}",
                                "MoveIt would plan but fail to execute. Add them to a controller in 'MoveIt Controllers'."))
        else:
            checks.append(Check(OK, f"MoveIt controller(s): {', '.join(names)}"))
        rc, _ = _load_yaml(config / "ros2_controllers.yaml")
        defined = set(((rc or {}).get("controller_manager") or {}).get("ros__parameters", {}) or {})
        undefined = [n for n in names if rc is not None and n not in defined]
        if undefined:
            checks.append(Check(WARNING, f"Controller(s) not in ros2_controllers.yaml: {', '.join(undefined)}",
                                "The demo launch cannot start them."))
    return checks
