"""Turn a 4x4 pose matrix into numbers a person can read."""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class PoseInfo:
    position: tuple   # x, y, z in metres
    rpy_deg: tuple    # roll, pitch, yaw in degrees (ROS convention: fixed axes x, y, z)
    quat_xyzw: tuple  # quaternion, x y z w order (w last), w kept >= 0
    gimbal_lock: bool = False  # pitch is +-90 degrees: roll and yaw cannot be told apart


def describe_pose(matrix) -> PoseInfo:
    m = np.asarray(matrix, dtype=float)
    rot = Rotation.from_matrix(m[:3, :3])
    quat = rot.as_quat()  # scipy order is x, y, z, w
    if quat[3] < 0:       # q and -q are the same rotation; show the tidy one
        quat = -quat
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # scipy warns at gimbal lock; we report it ourselves
        rpy = tuple(float(v) for v in rot.as_euler("xyz", degrees=True))
    return PoseInfo(
        position=tuple(float(v) for v in m[:3, 3]),
        rpy_deg=rpy,
        quat_xyzw=tuple(float(v) for v in quat),
        gimbal_lock=abs(abs(rpy[1]) - 90.0) < 1e-3,
    )


def format_pose(info: PoseInfo, frame: str, tool: str) -> str:
    x, y, z = info.position
    r, p, w = info.rpy_deg
    qx, qy, qz, qw = info.quat_xyzw
    note = "\n(Pitch is 90 degrees, so roll and yaw cannot be told apart. Use the quaternion.)" if info.gimbal_lock else ""
    return (
        f"Tool '{tool}' in frame '{frame}'\n"
        f"Position (m):  x {x:8.4f}   y {y:8.4f}   z {z:8.4f}\n"
        f"Roll/pitch/yaw (deg):  {r:7.2f}  {p:7.2f}  {w:7.2f}\n"
        f"Quaternion x,y,z,w:  {qx:7.4f} {qy:7.4f} {qz:7.4f} {qw:7.4f}"
        f"{note}"
    )
