import math

import pytest

pytest.importorskip("PySide6")
from PySide6 import QtWidgets  # noqa: E402

from tests.test_robot_loader import TWO_LINK, find_ur_xacro  # noqa: E402
from core.model.robot_loader import load_robot, parse_xacro_args  # noqa: E402
from ui.joint_panel import JointPanel  # noqa: E402
from ui.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture()
def two_link_path(tmp_path):
    path = tmp_path / "r.urdf"
    path.write_text(TWO_LINK)
    return str(path)


def test_panel_has_one_row_per_movable_joint_and_respects_limits(app, two_link_path):
    panel = JointPanel()
    panel.set_robot(load_robot(two_link_path))
    assert list(panel.values()) == ["j1"]
    panel.set_value("j1", 10.0)                       # far beyond the 1.5 rad limit
    assert panel.values()["j1"] == pytest.approx(1.5, abs=1e-3)
    assert panel.values()["j1"] <= 1.5                # never past the limit
    panel.set_value("j1", -10.0)
    assert panel.values()["j1"] >= -1.5
    spin = panel._rows["j1"]["spin"]
    assert spin.maximum() == pytest.approx(math.degrees(1.5), abs=0.01)


def test_slider_and_spin_box_stay_in_step(app, two_link_path):
    panel = JointPanel()
    panel.set_robot(load_robot(two_link_path))
    row = panel._rows["j1"]
    row["slider"].setValue(1000)                      # slider to the far right
    assert panel.values()["j1"] == pytest.approx(1.5, abs=1e-3)
    row["slider"].setValue(500)                       # middle of -1.5..1.5 is 0
    assert panel.values()["j1"] == pytest.approx(0.0, abs=1e-3)
    row["spin"].setValue(45.0)                        # typed value moves the slider too
    assert panel.values()["j1"] == pytest.approx(math.radians(45), abs=1e-6)
    expected_pos = round((math.radians(45) + 1.5) / 3.0 * 1000)
    assert row["slider"].value() == expected_pos


def test_zero_pose_button(app, two_link_path):
    panel = JointPanel()
    panel.set_robot(load_robot(two_link_path))
    panel.set_value("j1", 1.0)
    panel.zero_button.click()
    assert panel.values()["j1"] == pytest.approx(0.0, abs=1e-9)


def test_window_moves_robot_and_updates_readout(app, two_link_path):
    win = MainWindow()
    win.show()
    assert win.load_robot_file(two_link_path)
    assert win.joint_panel.tool_link() == "arm"
    before = win.viewport._robot_actors[1][1].user_matrix.copy()
    win.joint_panel.set_value("j1", math.radians(45))
    after = win.viewport._robot_actors[1][1].user_matrix
    assert not (before == after).all()
    text = win.joint_panel.pose_label.text()
    assert "45.00" in text                            # yaw of the arm link is 45 degrees
    assert "1.0000" in text                           # the joint sits 1 m along x
    win.close_robot()
    assert not win.joint_panel.isEnabled()
    win.close()


def test_changing_robot_resets_the_panel(app, two_link_path):
    win = MainWindow()
    assert win.load_robot_file(two_link_path)
    win.joint_panel.set_value("j1", 1.0)
    assert win.load_robot_file(two_link_path)
    assert win.joint_panel.values()["j1"] == 0.0
    win.close()


@pytest.mark.skipif(find_ur_xacro() is None, reason="ur_description is not installed")
def test_real_ur5e_tool_position_from_the_sliders(app):
    win = MainWindow()
    assert win.load_robot_file(find_ur_xacro(), parse_xacro_args("name:=ur ur_type:=ur5e"))
    assert win.joint_panel.tool_link() == "tool0"
    assert len(win.joint_panel.values()) == 6
    win.joint_panel.set_value("shoulder_lift_joint", math.radians(-90))
    win.joint_panel.set_value("elbow_joint", math.radians(90))
    text = win.joint_panel.pose_label.text()
    # this pose puts tool0 at (0.3922, 0.2329, 0.4878): checked earlier against the loader's own maths
    for expected in ("0.3922", "0.2329", "0.4878"):
        assert expected in text, text
    win.close()


def test_backend_choice_and_routing(app, two_link_path, monkeypatch):
    import numpy as np
    from core.backend import LocalBackend
    win = MainWindow()
    win.show()
    assert win.backend.name == "Local"
    combo = win.backend_combo
    moveit_index = combo.findText("MoveIt")
    assert not combo.model().item(moveit_index).isEnabled()      # greyed out: not connected yet
    combo.setCurrentText("MoveIt")                                # forcing it in code must not switch
    assert win.backend.name == "Local" and combo.currentText() == "Local"
    assert "Local" in win.backend_label.text()
    # the tool pose readout must come from the backend, not straight from the model
    fake = np.eye(4)
    fake[:3, 3] = [9, 8, 7]
    monkeypatch.setattr(LocalBackend, "forward_kinematics", lambda self, joints, link: fake)
    assert win.load_robot_file(two_link_path)
    assert "9.0000" in win.joint_panel.pose_label.text()
    win.close()
