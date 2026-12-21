"""Keyboard teleop: which key does what, and how far the arm moves for a key that is held down.

No Qt in here, so it can be tested without a screen. The UI (ui/teleop_panel.py) feeds it key names
("A", "W", "Space", ...) and the time that passed, and applies the joint values that come back.

Two modes:
  joint mode  - one joint is selected (keys 1..9); A / D (or Left / Right) turn it down / up.
  tool mode   - the tool moves in a straight line or turns; the joint values are found by asking the
                backend for inverse kinematics, so whoever writes better IK later gets used automatically.

Joints never go past their limits. If the tool would have to leave the arm's reach, the arm simply stops
and the status line says why.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from core.backend.base import BackendError

MODE_JOINT = "joint"
MODE_TOOL = "tool"
FRAME_BASE = "base"
FRAME_TOOL = "tool"

# Keys that act while they are held down. Joint mode: +1 or -1 for the selected joint.
JOINT_KEYS = {"A": -1.0, "LEFT": -1.0, "D": 1.0, "RIGHT": 1.0}
# Tool mode: (x, y, z, roll, pitch, yaw) direction per key. x forward, y left, z up (ROS convention).
TOOL_KEYS = {
    "W": (1, 0, 0, 0, 0, 0), "S": (-1, 0, 0, 0, 0, 0),
    "A": (0, 1, 0, 0, 0, 0), "D": (0, -1, 0, 0, 0, 0),
    "E": (0, 0, 1, 0, 0, 0), "Q": (0, 0, -1, 0, 0, 0),
    "U": (0, 0, 0, 1, 0, 0), "O": (0, 0, 0, -1, 0, 0),
    "I": (0, 0, 0, 0, 1, 0), "K": (0, 0, 0, 0, -1, 0),
    "J": (0, 0, 0, 0, 0, 1), "L": (0, 0, 0, 0, 0, -1),
}
HELD_KEYS = set(JOINT_KEYS) | set(TOOL_KEYS)
MAX_JOINT_KEYS = 9
SCALE_MIN, SCALE_MAX, SCALE_FACTOR = 0.1, 4.0, 1.25
MAX_FRAME_TIME_S = 0.1          # a stalled window must not make the arm jump
MAX_JOINT_JUMP_RAD = 0.35       # in one tick; more than this means the IK flipped to another arm pose

HELP_TEXT = (
    "1-9   choose the joint\n"
    "A / D (or Left / Right)   joint - / +\n"
    "M   switch joint mode / tool mode\n"
    "Tool mode:  W S forward/back,  A D left/right,  E Q up/down\n"
    "            U O roll,  I K pitch,  J L yaw\n"
    "+ / -   faster / slower\n"
    "H   zero pose\n"
    "Space (or Esc)   stop / resume"
)


@dataclass
class TeleopState:
    mode: str = MODE_JOINT
    joint_index: int = 0
    frame: str = FRAME_BASE          # tool mode: move along the base axes or the tool's own axes
    paused: bool = False
    joint_speed_deg: float = 30.0    # degrees per second at speed x1
    tool_speed_mm: float = 100.0     # millimetres per second at speed x1
    tool_turn_deg: float = 30.0      # degrees per second at speed x1
    scale: float = 1.0               # the + / - keys


@dataclass
class KeyResult:
    """What a single key press did. `action` is "home" when the UI has to zero the arm."""
    action: str = ""
    message: str = ""


@dataclass
class StepResult:
    joints: dict | None = None       # new joint values to apply, or None when nothing moved
    message: str = ""                # why it stopped, or what is moving
    blocked: bool = False            # True when a held key could not move the arm


def normalise_key(name: str) -> str:
    """Upper-case so 'a' and 'A' are the same key; '=' counts as '+' (same key on most keyboards)."""
    if name == " ":
        return "SPACE"
    name = name.strip().upper()
    return {"=": "+", "ESCAPE": "ESC", "_": "-"}.get(name, name)


def jog_joint(model, joints: dict, name: str, amount: float) -> tuple[dict, bool]:
    """Move one joint by `amount` (rad or m), held inside its limits. Second value: True if it hit a limit."""
    joint = next((j for j in model.movable_joints if j.name == name), None)
    if joint is None:
        raise BackendError(f"The robot has no movable joint called '{name}'.")
    lo = -math.pi if joint.lower is None else joint.lower
    hi = math.pi if joint.upper is None else joint.upper
    wanted = joints.get(name, 0.0) + amount
    value = min(max(wanted, lo), hi)
    out = dict(joints)
    out[name] = value
    return out, abs(value - wanted) > 1e-12


@contextlib.contextmanager
def _quick_ik(backend):
    """Teleop only needs an answer next to where the arm already is, so skip random restarts.

    Our LocalBackend would otherwise spend up to a second hunting for a far-away answer every time the
    arm is stopped at the edge of its reach. Other backends have no such setting and are left alone."""
    options = getattr(backend, "ik_options", None)
    if options is None:
        yield
        return
    saved = (options.restarts, options.time_budget_s)
    options.restarts, options.time_budget_s = 0, 0.05
    try:
        yield
    finally:
        options.restarts, options.time_budget_s = saved


def jog_tool(backend, joints: dict, link: str, delta: np.ndarray, frame: str,
             max_jump: float = MAX_JOINT_JUMP_RAD) -> tuple[dict | None, str]:
    """Move the tool by delta = (dx, dy, dz in metres, then a turn as a rotation vector in radians).

    Returns (new joint values, "") or (None, reason it could not move)."""
    current = backend.forward_kinematics(joints, link)
    d_pos, d_rot = np.asarray(delta[:3], float), np.asarray(delta[3:], float)
    rot_now = current[:3, :3]
    target = np.eye(4)
    if frame == FRAME_TOOL:
        target[:3, 3] = current[:3, 3] + rot_now @ d_pos
        target[:3, :3] = rot_now @ Rotation.from_rotvec(d_rot).as_matrix()
    else:
        target[:3, 3] = current[:3, 3] + d_pos
        target[:3, :3] = Rotation.from_rotvec(d_rot).as_matrix() @ rot_now
    with _quick_ik(backend):
        result = backend.inverse_kinematics(target, link, seed=joints)
    if not result.success or result.joints is None:
        return None, "Stopped: the tool cannot go further that way (edge of reach or a joint limit)."
    biggest = max(abs(result.joints[n] - joints.get(n, 0.0)) for n in result.joints)
    if biggest > max_jump:
        return None, "Stopped: the arm is near a singular pose and would swing to another position."
    return result.joints, ""


@dataclass
class TeleopController:
    state: TeleopState = field(default_factory=TeleopState)

    # ---- single key presses ---------------------------------------------------
    def press(self, key: str, joint_names: list[str]) -> KeyResult:
        """Handle a key that does one thing when pressed (not the held movement keys)."""
        key = normalise_key(key)
        st = self.state
        if key in ("SPACE", "ESC"):
            st.paused = not st.paused
            return KeyResult(message="STOPPED. Press Space to continue." if st.paused else "Teleop is on again.")
        if key == "M":
            st.mode = MODE_TOOL if st.mode == MODE_JOINT else MODE_JOINT
            return KeyResult(message=f"{st.mode.capitalize()} mode.")
        if key == "H":
            return KeyResult(action="home", message="Back to the zero pose.")
        if key in ("+", "-"):
            st.scale = min(SCALE_MAX, max(SCALE_MIN, st.scale * (SCALE_FACTOR if key == "+" else 1 / SCALE_FACTOR)))
            return KeyResult(message=f"Speed x{st.scale:.2f}")
        if len(key) == 1 and key.isdigit() and key != "0":
            index = int(key) - 1
            if index < min(len(joint_names), MAX_JOINT_KEYS):
                st.joint_index = index
                st.mode = MODE_JOINT
                return KeyResult(message=f"Joint {key}: {joint_names[index]}")
            return KeyResult(message=f"The robot has no joint {key}.")
        return KeyResult()

    # ---- held keys -----------------------------------------------------------------
    def moving_keys(self, held: set[str]) -> set[str]:
        """The held keys that do something in the current mode."""
        table = JOINT_KEYS if self.state.mode == MODE_JOINT else TOOL_KEYS
        return {k for k in held if k in table}

    def step(self, dt: float, held: set[str], model, backend, link: str, joints: dict) -> StepResult:
        """Move the arm for `dt` seconds with the keys in `held`. Does nothing when paused."""
        st = self.state
        keys = self.moving_keys(held)
        if st.paused or not keys or model is None:
            return StepResult()
        dt = min(max(dt, 0.0), MAX_FRAME_TIME_S)
        if st.mode == MODE_JOINT:
            return self._step_joint(dt, keys, model, joints)
        return self._step_tool(dt, keys, backend, link, joints)

    def _step_joint(self, dt, keys, model, joints) -> StepResult:
        st = self.state
        movable = model.movable_joints
        if not movable:
            return StepResult(message="The robot has no movable joints.", blocked=True)
        st.joint_index = min(st.joint_index, len(movable) - 1)
        joint = movable[st.joint_index]
        direction = sum(JOINT_KEYS[k] for k in keys)
        if direction == 0:
            return StepResult()
        speed = math.radians(st.joint_speed_deg) if joint.type != "prismatic" else st.tool_speed_mm / 1000.0
        new, at_limit = jog_joint(model, joints, joint.name, direction * speed * st.scale * dt)
        if at_limit and abs(new[joint.name] - joints.get(joint.name, 0.0)) < 1e-12:
            return StepResult(message=f"{joint.name} is at its limit.", blocked=True)
        return StepResult(new, f"{joint.name} at its limit." if at_limit else "")

    def _step_tool(self, dt, keys, backend, link, joints) -> StepResult:
        st = self.state
        direction = np.sum([TOOL_KEYS[k] for k in keys], axis=0).astype(float)
        if not np.any(direction):
            return StepResult()
        delta = np.concatenate([
            direction[:3] * st.tool_speed_mm / 1000.0 * st.scale * dt,
            direction[3:] * math.radians(st.tool_turn_deg) * st.scale * dt,
        ])
        try:
            new, why = jog_tool(backend, joints, link, delta, st.frame)
        except BackendError as err:
            return StepResult(message=str(err), blocked=True)
        if new is None:
            return StepResult(message=why, blocked=True)
        return StepResult(new)
