"""The MoveIt panel: is this computer ready, which MoveIt config to use, Start / Stop, and the log."""
from __future__ import annotations

import html
import os
import re
import signal
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from core.moveit.checks import ERROR, INFO, OK, WARNING, Check, has_errors, summary
from core.moveit.config_package import ConfigPackage, check_config_package, find_config_packages
from core.moveit.environment import check_environment, find_ros_install
from core.moveit.launching import LaunchMonitor, build_launch_plan, classify_line, is_noise

STOPPED, STARTING, READY, STOPPING, CRASHED = "stopped", "starting", "ready", "stopping", "crashed"
RUNNING_STATES = (STARTING, READY, STOPPING)
ICONS = {OK: ("✔", "#2e8b57"), INFO: ("ℹ", "#7f8c8d"), WARNING: ("⚠", "#b9770e"), ERROR: ("✖", "#c0392b")}
LOG_COLORS = {"error": "#c0392b", "warning": "#b9770e", "info": None, "app": "#7f8c8d"}
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
GRACEFUL_MS, TERMINATE_MS = 10_000, 5_000     # how long Stop waits before it gets rougher


class MoveItPanel(QtWidgets.QWidget):
    stateChanged = QtCore.Signal(str)
    packageChanged = QtCore.Signal(str)    # path of the chosen config package ("" for none)
    foldersChanged = QtCore.Signal(list)   # the folders we search for config packages

    def __init__(self, folders=(), preferred: str = "", env_checker=None, ros_root: Path = Path("/opt/ros"),
                 parent=None):
        super().__init__(parent)
        self.ros_root = ros_root
        self.folders: list[str] = [str(f) for f in folders]
        self._preferred = preferred
        self._env_checker = env_checker or (
            lambda own_groups=(): check_environment(ros_root=self.ros_root, own_groups=own_groups))
        self.make_command = self._default_command    # tests replace this
        self.model = None
        self.packages: list[ConfigPackage] = []
        self.checks: list[Check] = []
        self.state = STOPPED
        self.process: QtCore.QProcess | None = None
        self.monitor = LaunchMonitor()
        self._pgid: int | None = None
        self._buffer = ""
        self._hidden = 0
        self._stop_requested = False
        self._term_timer = self._single_shot(self._terminate)
        self._kill_timer = self._single_shot(lambda: self._signal_group(signal.SIGKILL))
        self._build_ui()
        self.refresh()

    # ---- building the panel ------------------------------------------------------------------------
    def _single_shot(self, slot) -> QtCore.QTimer:
        timer = QtCore.QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(slot)
        return timer

    def _build_ui(self) -> None:
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("MoveIt config:"))
        self.package_combo = QtWidgets.QComboBox()
        self.package_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.package_combo.setMinimumWidth(260)
        self.package_combo.currentIndexChanged.connect(self._on_package_chosen)
        top.addWidget(self.package_combo, 1)
        self.add_folder_button = QtWidgets.QPushButton("Add folder...")
        self.add_folder_button.setToolTip("Choose a folder that holds MoveIt config packages (or one package itself)")
        self.add_folder_button.clicked.connect(self.add_folder_dialog)
        top.addWidget(self.add_folder_button)
        self.recheck_button = QtWidgets.QPushButton("Re-check")
        self.recheck_button.clicked.connect(self.refresh)
        top.addWidget(self.recheck_button)

        self.checklist = QtWidgets.QTextBrowser()
        self.checklist.setMinimumHeight(110)

        run = QtWidgets.QHBoxLayout()
        self.start_button = QtWidgets.QPushButton("Start MoveIt")
        self.start_button.clicked.connect(self.start)
        self.stop_button = QtWidgets.QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop)
        self.status_label = QtWidgets.QLabel()
        self.args_edit = QtWidgets.QLineEdit()
        self.args_edit.setPlaceholderText("Extra launch arguments (optional), for example  use_sim_time:=true")
        self.args_edit.textChanged.connect(self._update_command_label)
        run.addWidget(self.start_button)
        run.addWidget(self.stop_button)
        run.addWidget(self.status_label)
        run.addWidget(self.args_edit, 1)

        self.command_label = QtWidgets.QLabel()
        self.command_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.command_label.setStyleSheet("color: gray;")
        self.hint_label = QtWidgets.QLabel()
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet("background: #fff4d6; color: #5a4300; padding: 6px; border-radius: 4px;")
        self.hint_label.hide()

        log_row = QtWidgets.QHBoxLayout()
        log_row.addWidget(QtWidgets.QLabel("Log"))
        self.hide_noise = QtWidgets.QCheckBox("Hide harmless timing warnings")
        self.hide_noise.setChecked(True)
        self.noise_label = QtWidgets.QLabel()
        self.noise_label.setStyleSheet("color: gray;")
        self.clear_button = QtWidgets.QPushButton("Clear")
        self.clear_button.clicked.connect(self._clear_log)
        log_row.addWidget(self.hide_noise)
        log_row.addWidget(self.noise_label)
        log_row.addStretch(1)
        log_row.addWidget(self.clear_button)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(3000)
        self.log.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
        self.log.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))

        # the checklist and the log sit side by side, so both stay readable in a short, wide panel
        log_box = QtWidgets.QWidget()
        log_layout = QtWidgets.QVBoxLayout(log_box)
        log_layout.setContentsMargins(0, 0, 0, 0)
        log_layout.addLayout(log_row)
        log_layout.addWidget(self.log, 1)
        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.splitter.addWidget(self.checklist)
        self.splitter.addWidget(log_box)
        self.splitter.setSizes([480, 640])

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addLayout(top)
        layout.addLayout(run)
        layout.addWidget(self.command_label)
        layout.addWidget(self.hint_label)
        layout.addWidget(self.splitter, 1)

    # ---- finding packages and checking ------------------------------------------------------------------------
    def set_robot(self, model) -> None:
        self.model = model
        self._run_checks()

    def set_folders(self, folders) -> None:
        self.folders = [str(f) for f in folders]
        self.refresh()

    def add_folder_dialog(self) -> None:
        start = self.folders[0] if self.folders else str(Path.home())
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose a folder with MoveIt config packages (for example ~/robo_arm_ui/ros_ws/src)", start)
        if folder:
            self.add_folder(folder)

    def add_folder(self, folder: str) -> None:
        if folder not in self.folders:
            self.folders.append(folder)
            self.foldersChanged.emit(list(self.folders))
        self.refresh()

    def selected_package(self) -> ConfigPackage | None:
        index = self.package_combo.currentIndex()
        return self.packages[index] if 0 <= index < len(self.packages) else None

    def refresh(self) -> None:
        """Look for packages again (also picks up a package built a moment ago) and re-run the checks."""
        keep = self.selected_package().path if self.selected_package() else Path(self._preferred) if self._preferred else None
        self.packages = find_config_packages(self.folders)
        self.package_combo.blockSignals(True)
        self.package_combo.clear()
        for pkg in self.packages:
            self.package_combo.addItem(pkg.label())
        if not self.packages:
            self.package_combo.addItem("(none found)")
        chosen = next((i for i, p in enumerate(self.packages) if keep and p.path == keep), 0)
        self.package_combo.setCurrentIndex(chosen)
        self.package_combo.blockSignals(False)
        self._run_checks()

    def _on_package_chosen(self) -> None:
        pkg = self.selected_package()
        self._preferred = str(pkg.path) if pkg else ""
        self.packageChanged.emit(self._preferred)
        self._run_checks()

    def _own_groups(self) -> tuple:
        try:
            return (os.getpgid(self.process.processId()),) if self._running() and self.process.processId() else ()
        except OSError:
            return ()

    def _run_checks(self) -> None:
        checks = list(self._env_checker(own_groups=self._own_groups()))
        pkg = self.selected_package()
        if pkg is None:
            checks.append(Check(ERROR, "No MoveIt config package found",
                                "Make one with the MoveIt Setup Assistant, or use 'Add folder...' to point at the "
                                f"folder that holds it. Looked in: {', '.join(self.folders) or '(no folders)'}"))
        else:
            checks.extend(check_config_package(pkg, self.model))
        self.checks = checks
        self._render_checks()
        self._update_command_label()
        self._update_buttons()

    def _render_checks(self) -> None:
        parts = [f"<b>{html.escape(summary(self.checks))}</b>"]
        order = {ERROR: 0, WARNING: 1, INFO: 2, OK: 3}           # problems first
        for c in sorted(self.checks, key=lambda c: order[c.level]):
            icon, color = ICONS[c.level]
            detail = f"<br><span style='color:gray'>&nbsp;&nbsp;&nbsp;{html.escape(c.detail)}</span>" if c.detail else ""
            parts.append(f"<span style='color:{color}'>{icon}</span> {html.escape(c.title)}{detail}")
        self.checklist.setHtml("<br>".join(parts))

    # ---- starting and stopping -----------------------------------------------------------------------------
    def _running(self) -> bool:
        return self.process is not None and self.process.state() != QtCore.QProcess.ProcessState.NotRunning

    def _default_command(self, pkg: ConfigPackage, extra_args: str):
        _, ros_folder = find_ros_install(ros_root=self.ros_root)
        if ros_folder is None:
            raise ValueError("ROS 2 was not found.")
        plan = build_launch_plan(pkg, ros_folder, extra_args)
        return plan.program, plan.args, plan.display

    def _update_command_label(self) -> None:
        pkg = self.selected_package()
        if pkg is None or pkg.launch_file() is None:
            self.command_label.setText("")
            return
        try:
            _, _, display = self.make_command(pkg, self.args_edit.text())
        except ValueError as err:
            self.command_label.setText(str(err))
            return
        self.command_label.setText(f"Runs:  {display}")

    def _update_buttons(self) -> None:
        running = self.state in RUNNING_STATES
        blocked = has_errors(self.checks)
        self.start_button.setEnabled(not running and not blocked)
        first_error = next((c.title for c in self.checks if c.level == ERROR), "")
        self.start_button.setToolTip(f"Cannot start yet: {first_error}" if blocked and not running else "")
        self.stop_button.setEnabled(self.state in (STARTING, READY))
        self.package_combo.setEnabled(not running)
        self.args_edit.setEnabled(not running)
        self.add_folder_button.setEnabled(not running)
        self.status_label.setText({
            STOPPED: "  Stopped  ", STARTING: "  Starting... (waiting for 'You can start planning now!')  ",
            READY: "  Running - ready to plan  ", STOPPING: "  Stopping...  ",
            CRASHED: "  Stopped unexpectedly - see the log  "}[self.state])

    def _set_state(self, state: str) -> None:
        if state != self.state:
            self.state = state
            self._update_buttons()
            self.stateChanged.emit(state)

    def start(self) -> None:
        pkg = self.selected_package()
        if self.state in RUNNING_STATES or pkg is None or has_errors(self.checks):
            return
        try:
            program, args, display = self.make_command(pkg, self.args_edit.text())
        except ValueError as err:
            self._app_line(f"Cannot start: {err}")
            return
        self.monitor = LaunchMonitor()
        self.hint_label.hide()
        self._buffer, self._pgid, self._stop_requested = "", None, False
        self.process = QtCore.QProcess(self)
        self.process.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._on_output)
        self.process.started.connect(self._on_started)
        self.process.finished.connect(self._on_finished)
        self.process.errorOccurred.connect(self._on_error)
        self._app_line(f"Starting:  {display}")
        self._set_state(STARTING)
        self.process.start(program, args)

    def stop(self) -> None:
        if self.state not in (STARTING, READY) or not self._running():
            return
        self._stop_requested = True
        self._set_state(STOPPING)
        self._app_line("Stopping MoveIt (like pressing Ctrl+C in the terminal)...")
        self._signal_group(signal.SIGINT)
        self._term_timer.start(GRACEFUL_MS)

    def _terminate(self) -> None:
        self._app_line("MoveIt is slow to stop, asking it more firmly...")
        self._signal_group(signal.SIGTERM)
        self._kill_timer.start(TERMINATE_MS)

    def _resolve_group(self) -> int | None:
        """The process group of MoveIt. Never our own: during the first instant after the start MoveIt still
        shares our group, and signalling that would stop this app."""
        if self._pgid is None and self.process is not None and self.process.processId():
            try:
                group = os.getpgid(self.process.processId())
            except OSError:
                return None
            if group != os.getpgrp():
                self._pgid = group
        return self._pgid

    def _signal_group(self, sig) -> None:
        group = self._resolve_group()
        try:
            if group is not None:
                os.killpg(group, sig)
            elif self._running():                        # group not separated yet: signal only the one program
                os.kill(self.process.processId(), sig)
        except (ProcessLookupError, PermissionError):
            pass

    def shutdown(self, timeout_ms: int = 8000) -> None:
        """Stop MoveIt and wait for it (used when the window closes, so no ROS programs are left running)."""
        if not self._running():
            return
        self._stop_requested = True
        self._signal_group(signal.SIGINT)
        if not self.process.waitForFinished(timeout_ms // 2):
            self._signal_group(signal.SIGTERM)
            if not self.process.waitForFinished(timeout_ms // 4):
                self._signal_group(signal.SIGKILL)
                self.process.waitForFinished(2000)
        self._signal_group(signal.SIGKILL)               # anything still left in the group

    # ---- what the process tells us ---------------------------------------------------------------------------
    def _on_started(self) -> None:
        self._resolve_group()

    def _on_error(self, error) -> None:
        if error == QtCore.QProcess.ProcessError.FailedToStart:
            self._app_line("Could not start the program. Is 'setsid' installed?")
            self._set_state(CRASHED)

    def _on_output(self) -> None:
        self._resolve_group()
        self._buffer += bytes(self.process.readAllStandardOutput()).decode("utf-8", "replace")
        *lines, self._buffer = self._buffer.split("\n")
        for line in lines:
            self._handle_line(line.rstrip("\r"))

    def _handle_line(self, raw: str) -> None:
        line = ANSI.sub("", raw)
        for hint in self.monitor.feed(line):
            self.hint_label.setText("<b>Hint:</b> " + html.escape(hint))
            self.hint_label.show()
        if self.monitor.ready and self.state == STARTING:
            self._set_state(READY)
        if self.hide_noise.isChecked() and is_noise(line):
            self._hidden += 1
            self.noise_label.setText(f"({self._hidden} hidden)")
            return
        self._log_line(line, classify_line(line))

    def _on_finished(self, code: int, status) -> None:
        self._term_timer.stop()
        self._kill_timer.stop()
        if self._buffer:
            self._handle_line(self._buffer)
            self._buffer = ""
        group = self._pgid
        if group is not None:                            # tidy up anything left behind
            try:
                os.killpg(group, signal.SIGTERM)
                QtCore.QTimer.singleShot(2000, lambda: self._kill_leftovers(group))
            except (ProcessLookupError, PermissionError):
                pass
        if self._stop_requested:
            self._app_line("MoveIt stopped.")
            self._set_state(STOPPED)
        else:
            self._app_line(f"MoveIt ended on its own (exit code {code}).")
            self._set_state(CRASHED)
        self._pgid = None
        self._run_checks()

    @staticmethod
    def _kill_leftovers(group: int) -> None:
        try:
            os.killpg(group, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    # ---- the log -----------------------------------------------------------------------------------------------
    def _app_line(self, text: str) -> None:
        self._log_line(f"[app] {text}", "app")

    def _log_line(self, text: str, kind: str) -> None:
        color = LOG_COLORS[kind]
        style = "white-space:pre;" + (f"color:{color};" if color else "")
        self.log.appendHtml(f"<span style='{style}'>{html.escape(text)}</span>")

    def _clear_log(self) -> None:
        self.log.clear()
        self._hidden = 0
        self.noise_label.setText("")
