import os
import signal
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
from PySide6 import QtCore, QtWidgets  # noqa: E402

import ui.moveit_panel as mp  # noqa: E402
from core.model.robot_loader import load_robot  # noqa: E402
from core.moveit.checks import OK, Check  # noqa: E402
from tests.test_moveit_checks import ARM_6, fake_ros, write_package  # noqa: E402
from ui.main_window import MainWindow  # noqa: E402
from ui.moveit_panel import CRASHED, READY, STARTING, STOPPED, MoveItPanel  # noqa: E402

pytestmark = pytest.mark.skipif(not hasattr(os, "killpg"), reason="process groups need Linux or macOS")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def all_ok(own_groups=()):
    return [Check(OK, "Pretend this computer is ready")]


def wait_for(app, condition, seconds=10.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if condition():
            return True
        time.sleep(0.02)
    app.processEvents()
    return condition()


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:                                   # a zombie is finished too
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def fake_launch(script: str):
    """Replace the real `ros2 launch` by a small shell script, run the same way (own process group)."""
    return lambda pkg, args: ("setsid", ["bash", "-c", script], "fake launch")


@pytest.fixture()
def ws(tmp_path):
    return write_package(tmp_path / "ws")


@pytest.fixture()
def panel(app, ws, tmp_path):
    p = MoveItPanel([ws.workspace / "src"], env_checker=all_ok, ros_root=fake_ros(tmp_path / "ros"))
    yield p
    p.shutdown(2000)


def started(app, panel, script, tmp_path):
    panel.make_command = fake_launch(script)
    panel.start()
    assert panel.state == STARTING


# ---- the checklist and the buttons ----------------------------------------------------------------------
def test_start_is_disabled_until_there_is_a_package(app, tmp_path):
    p = MoveItPanel([tmp_path / "empty"], env_checker=all_ok)
    assert p.selected_package() is None and not p.start_button.isEnabled()
    assert "No MoveIt config package found" in p.checklist.toPlainText()
    assert "Cannot start yet" in p.start_button.toolTip()


def test_a_good_package_enables_start_and_shows_the_command(app, ws, tmp_path):
    p = MoveItPanel([ws.workspace / "src"], env_checker=all_ok, ros_root=fake_ros(tmp_path / "ros"))
    assert p.selected_package().name == "arm_moveit_config"
    assert p.start_button.isEnabled() and not p.stop_button.isEnabled()
    text = p.checklist.toPlainText()
    assert "Ready" in text and "arm_moveit_config is built" in text
    p.args_edit.setText("use_sim_time:=true")
    assert p.command_label.text() == "Runs:  ros2 launch arm_moveit_config demo.launch.py use_sim_time:=true"
    assert "ROS 2 was not found" in MoveItPanel([ws.workspace / "src"], env_checker=all_ok,
                                                ros_root=tmp_path / "none").command_label.text()


def test_a_problem_in_the_config_blocks_start_and_explains_it(app, tmp_path):
    pkg = write_package(tmp_path / "ws", accel=False)
    p = MoveItPanel([pkg.workspace / "src"], env_checker=all_ok)
    assert not p.start_button.isEnabled()
    assert "No acceleration limit" in p.checklist.toPlainText()
    p.make_command = fake_launch("sleep 300")   # something that WOULD run if Start were allowed
    p.start()                                   # pressing Start anyway does nothing
    assert p.state == STOPPED and p.process is None


def test_the_robot_is_compared_with_the_config(app, ws, tmp_path):
    path = tmp_path / "arm.urdf"
    path.write_text(ARM_6.replace('name="arm6"', 'name="renamed"'))
    p = MoveItPanel([ws.workspace / "src"], env_checker=all_ok)
    p.set_robot(load_robot(str(path)))
    assert "Robot name differs" in p.checklist.toPlainText()
    p.set_robot(None)
    assert "No robot loaded" in p.checklist.toPlainText()


def test_recheck_finds_a_package_built_later(app, tmp_path):
    p = MoveItPanel([tmp_path / "ws" / "src"], env_checker=all_ok)
    assert p.selected_package() is None
    write_package(tmp_path / "ws")
    p.recheck_button.click()
    assert p.selected_package() is not None and p.start_button.isEnabled()


def test_the_chosen_package_is_remembered_and_folders_are_reported(app, tmp_path):
    a, b = write_package(tmp_path / "a", name="a_moveit_config"), write_package(tmp_path / "b", name="b_moveit_config")
    seen, folders = [], []
    p = MoveItPanel([a.workspace / "src", b.workspace / "src"], env_checker=all_ok)
    p.packageChanged.connect(seen.append)
    p.foldersChanged.connect(folders.append)
    p.package_combo.setCurrentIndex(1)
    assert seen == [str(b.path)]
    p.add_folder(str(tmp_path / "somewhere"))
    assert folders == [[str(a.workspace / "src"), str(b.workspace / "src"), str(tmp_path / "somewhere")]]
    p.refresh()                                              # still on package b after a refresh
    assert p.selected_package().name == "b_moveit_config"
    again = MoveItPanel([a.workspace / "src", b.workspace / "src"], preferred=str(b.path), env_checker=all_ok)
    assert again.selected_package().name == "b_moveit_config"


# ---- real processes -----------------------------------------------------------------------------------------
BACKGROUND_CHILD = """
sleep 300 &
echo $! > {pidfile}
echo "[INFO] [move_group]: Loading the robot"
echo "[WARN] [controller_manager]: Overrun detected! The controller manager missed its desired rate"
echo "[ERROR] [move_group]: No acceleration limit was defined for joint shoulder_pan_joint!"
echo "[INFO] [move_group]: You can start planning now!"
wait
"""


def test_start_ready_log_hint_and_stop_with_no_program_left_behind(app, panel, tmp_path):
    pidfile = tmp_path / "child.pid"
    started(app, panel, BACKGROUND_CHILD.format(pidfile=pidfile), tmp_path)
    assert wait_for(app, lambda: panel.state == READY)
    assert panel.stop_button.isEnabled() and not panel.start_button.isEnabled()
    assert not panel.package_combo.isEnabled()                      # cannot switch package while running
    log = panel.log.toPlainText()
    assert "Loading the robot" in log and "You can start planning now!" in log
    assert "Overrun detected" not in log and panel.noise_label.text() == "(1 hidden)"
    assert "acceleration limit" in log and "#c0392b" in panel.log.document().toHtml()   # shown, and in red
    assert not panel.hint_label.isHidden()
    assert "joint_limits.yaml" in panel.hint_label.text()
    child = int(pidfile.read_text())
    assert alive(child)

    panel.stop()
    assert wait_for(app, lambda: panel.state == STOPPED)
    assert wait_for(app, lambda: not alive(child), 5), "a program started by MoveIt was left running"
    assert "MoveIt stopped." in panel.log.toPlainText()
    assert panel.start_button.isEnabled()


def test_showing_the_timing_warnings_again(app, panel, tmp_path):
    panel.hide_noise.setChecked(False)
    started(app, panel, 'echo "[WARN] Overrun detected! x"; sleep 300', tmp_path)
    assert wait_for(app, lambda: "Overrun detected" in panel.log.toPlainText())
    panel.stop()
    assert wait_for(app, lambda: panel.state == STOPPED)


def test_a_launch_that_dies_by_itself_is_reported_as_unexpected(app, panel, tmp_path):
    started(app, panel, 'echo "[ERROR] [launch]: Package \'x\' not found"; exit 3', tmp_path)
    assert wait_for(app, lambda: panel.state == CRASHED)
    assert "exit code 3" in panel.log.toPlainText()
    assert "colcon build" in panel.hint_label.text()
    assert "unexpectedly" in panel.status_label.text()
    assert panel.start_button.isEnabled()                            # can try again


def test_a_program_that_ignores_stop_is_ended_in_the_end(app, panel, tmp_path, monkeypatch):
    monkeypatch.setattr(mp, "GRACEFUL_MS", 200)
    monkeypatch.setattr(mp, "TERMINATE_MS", 200)
    pidfile = tmp_path / "stubborn.pid"
    started(app, panel, f"trap '' INT TERM; sleep 300 & echo $! > {pidfile}; echo '[INFO] up'; while true; do sleep 0.2; done",
            tmp_path)
    assert wait_for(app, lambda: "up" in panel.log.toPlainText())
    child = int(pidfile.read_text())
    panel.stop()
    assert wait_for(app, lambda: panel.state == STOPPED, 8)
    assert "more firmly" in panel.log.toPlainText()
    assert wait_for(app, lambda: not alive(child), 5)


def test_closing_the_window_stops_everything(app, panel, tmp_path):
    pidfile = tmp_path / "child.pid"
    started(app, panel, BACKGROUND_CHILD.format(pidfile=pidfile), tmp_path)
    assert wait_for(app, lambda: panel.state == READY)
    child = int(pidfile.read_text())
    leader = panel.process.processId()
    panel.shutdown()
    assert not alive(leader) and wait_for(app, lambda: not alive(child), 5)


def test_stop_never_signals_our_own_process_group(app, panel, tmp_path):
    """If MoveIt has not left our process group yet, a group signal would stop this very program."""
    assert os.getpgrp() == os.getpgid(0)
    panel.make_command = lambda pkg, args: ("bash", ["-c", "sleep 300"], "no setsid on purpose")
    panel.start()
    assert wait_for(app, lambda: panel.process.processId() != 0)
    assert os.getpgid(panel.process.processId()) == os.getpgrp()     # it shares our group
    panel.stop()                                                      # must end only that one program
    assert wait_for(app, lambda: panel.state == STOPPED)


def test_a_program_that_cannot_start_is_reported(app, panel):
    panel.make_command = lambda pkg, args: ("/no/such/program", [], "x")
    panel.start()
    assert wait_for(app, lambda: panel.state == CRASHED)
    assert "Could not start" in panel.log.toPlainText()


def test_bad_extra_arguments_are_explained_not_a_crash(app, panel):
    panel.args_edit.setText("name:='unclosed")
    assert "quotes" in panel.command_label.text()
    panel.start()
    assert panel.state == STOPPED


# ---- inside the main window ---------------------------------------------------------------------------------
def test_main_window_has_the_panel_and_passes_the_robot_on(app, tmp_path):
    ws = write_package(tmp_path / "ws")
    path = tmp_path / "arm.urdf"
    path.write_text(ARM_6)
    win = MainWindow()
    win.show()
    assert win.moveit_dock.windowTitle() == "MoveIt" and win.moveit_panel.parent() is not None
    win.moveit_panel._env_checker = all_ok
    win.moveit_panel.set_folders([ws.workspace / "src"])
    assert win.load_robot_file(str(path))
    assert win.moveit_panel.model is win.robot
    assert "Every movable joint is in a planning group" in win.moveit_panel.checklist.toPlainText()
    win.close_robot()
    assert win.moveit_panel.model is None
    assert any("MoveIt config" in a.text() for a in win.menuBar().actions()[0].menu().actions())   # in the File menu
    win.close()


def test_the_tests_do_not_touch_the_real_settings(app):
    assert "qt-settings" in QtCore.QSettings("Spaceborn", "RobotArmUI").fileName()
