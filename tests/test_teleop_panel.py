import math

import pytest

pytest.importorskip("PySide6")
from PySide6 import QtCore, QtTest, QtWidgets  # noqa: E402

from core.ros.joint_state_link import FakeJointStateSource  # noqa: E402
from tests.test_backend import ARM_6  # noqa: E402
from ui.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture()
def window(app, tmp_path):
    path = tmp_path / "arm6.urdf"
    path.write_text(ARM_6)
    w = MainWindow(source_factory=FakeJointStateSource)
    w.show()
    w.activateWindow()
    assert w.load_robot_file(str(path))
    yield w
    w.teleop_panel.release_keys()
    w.close()


def joints(w):
    return w.joint_panel.values()


def test_dock_is_there_and_ready_after_loading_a_robot(window):
    panel = window.teleop_panel
    assert panel.isEnabled() and panel.joint_combo.count() == 6
    assert panel.joint_combo.itemText(0).startswith("1: j1")
    assert "Joint mode" in panel.status.text()


def test_held_key_moves_the_selected_joint_and_release_stops_it(window):
    panel = window.teleop_panel
    panel.key_down("2")                              # choose joint 2
    assert panel.joint_combo.currentData() == "j2"
    panel.key_down("D")                              # moves at once on the key press
    first = joints(window)["j2"]
    assert first > 0
    QtTest.QTest.qWait(150)                          # and keeps moving while held
    assert joints(window)["j2"] > first
    panel.key_up("D")
    assert not panel.timer.isActive()
    settled = joints(window)["j2"]
    QtTest.QTest.qWait(100)
    assert joints(window)["j2"] == settled
    assert joints(window)["j1"] == 0.0               # only the chosen joint moved


def test_selected_joint_is_highlighted_in_the_joint_panel(window):
    panel = window.teleop_panel
    panel.key_down("3")
    label = window.joint_panel._rows["j3"]["label"]
    assert "bold" in label.styleSheet()
    assert window.joint_panel._rows["j1"]["label"].styleSheet() == ""
    panel.on_box.setChecked(False)                   # switching teleop off clears the highlight
    assert label.styleSheet() == ""


def test_space_stops_everything_and_home_zeroes_the_arm(window):
    panel = window.teleop_panel
    window.joint_panel.set_values({"j1": 0.5, "j4": -0.4})
    held_still = joints(window)["j1"]                # the spin box rounds to 0.01 degrees
    panel.key_down("Space")
    assert panel.controller.state.paused and panel.stop_button.isChecked()
    assert panel.key_down("D") is True and joints(window)["j1"] == held_still     # nothing moves while stopped
    panel.key_down("SPACE")
    assert not panel.controller.state.paused
    panel.key_down("H")
    assert all(abs(v) < 1e-9 for v in joints(window).values())


def test_tool_mode_moves_the_tool_pose_readout(window):
    panel = window.teleop_panel
    window.joint_panel.set_values({"j1": 0.2, "j2": 0.6, "j3": -0.9, "j4": 0.1, "j5": 0.7})
    before = window.backend.forward_kinematics(joints(window), "tool")[:3, 3].copy()
    panel.key_down("M")
    panel.key_down("E")                              # up
    panel.key_up("E")
    after = window.backend.forward_kinematics(joints(window), "tool")[:3, 3]
    assert after[2] > before[2]
    assert "Tool mode" in panel.status.text()


def test_keys_do_nothing_while_following_a_running_robot(window):
    panel = window.teleop_panel
    window.follow_act.setChecked(True)
    assert not panel.isEnabled() and "copying the running robot" in panel.status.text()
    window.joint_panel.set_following(True)
    panel.key_down("D")
    assert not panel.timer.isActive()
    window.follow_act.setChecked(False)
    assert panel.isEnabled()


def test_loading_another_robot_or_closing_it_resets_the_panel(window):
    panel = window.teleop_panel
    panel.key_down("5")
    window.close_robot()
    assert not panel.isEnabled() and panel.joint_combo.count() == 0
    assert "Load a robot" in panel.status.text()


def test_real_key_events_reach_the_teleop_but_not_text_boxes(window, monkeypatch):
    # a virtual display has no window manager, so no window ever counts as "active": pretend it is
    monkeypatch.setattr(QtWidgets.QWidget, "isActiveWindow", lambda self: True)
    window.viewport.setFocus()
    QtTest.QTest.keyPress(window.viewport, QtCore.Qt.Key.Key_D)
    QtTest.QTest.qWait(80)
    QtTest.QTest.keyRelease(window.viewport, QtCore.Qt.Key.Key_D)
    assert joints(window)["j1"] > 0
    spin = window.joint_panel._rows["j1"]["spin"]
    spin.setFocus()                                  # typing in a number box must not drive the arm
    before = joints(window)["j1"]
    QtTest.QTest.keyClick(spin, QtCore.Qt.Key.Key_D)
    assert joints(window)["j1"] == pytest.approx(before)
    assert not math.isnan(before)
