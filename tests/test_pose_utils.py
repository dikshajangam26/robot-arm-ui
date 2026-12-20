import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from core.model.pose_utils import describe_pose, format_pose


def matrix(rotation=None, translation=(0, 0, 0)):
    m = np.eye(4)
    if rotation is not None:
        m[:3, :3] = rotation.as_matrix()
    m[:3, 3] = translation
    return m


def test_identity():
    info = describe_pose(np.eye(4))
    assert info.position == (0, 0, 0)
    assert info.rpy_deg == pytest.approx((0, 0, 0))
    assert info.quat_xyzw == pytest.approx((0, 0, 0, 1))


def test_yaw_90_about_z():
    info = describe_pose(matrix(Rotation.from_euler("z", 90, degrees=True), (1, 2, 3)))
    assert info.position == pytest.approx((1, 2, 3))
    assert info.rpy_deg == pytest.approx((0, 0, 90))
    assert info.quat_xyzw == pytest.approx((0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)))


def test_roll_pitch_yaw_round_trip_uses_fixed_axes():
    # ROS convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
    rot = Rotation.from_matrix(
        Rotation.from_euler("z", 30, degrees=True).as_matrix()
        @ Rotation.from_euler("y", 20, degrees=True).as_matrix()
        @ Rotation.from_euler("x", 10, degrees=True).as_matrix())
    assert describe_pose(matrix(rot)).rpy_deg == pytest.approx((10, 20, 30))


def test_quaternion_sign_is_tidy():
    # a 350 degree turn about z can come out with negative w; we always show w >= 0
    info = describe_pose(matrix(Rotation.from_euler("z", 350, degrees=True)))
    assert info.quat_xyzw[3] >= 0
    assert abs(info.rpy_deg[2]) == pytest.approx(10)


def test_format_mentions_frame_tool_and_numbers():
    text = format_pose(describe_pose(matrix(None, (0.8172, 0.2329, 0.0628))), "world", "tool0")
    for expected in ("tool0", "world", "0.8172", "0.2329", "0.0628", "Quaternion x,y,z,w"):
        assert expected in text


def test_gimbal_lock_is_flagged_not_warned(recwarn):
    info = describe_pose(matrix(Rotation.from_euler("y", 90, degrees=True)))
    assert info.gimbal_lock
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]
    assert "cannot be told apart" in format_pose(info, "world", "tool0")
    assert not describe_pose(matrix(Rotation.from_euler("y", 45, degrees=True))).gimbal_lock
