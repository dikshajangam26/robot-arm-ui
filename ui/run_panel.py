"""The Run on robot dock: send the planned movement to the robot's trajectory controller, with a Stop button.

This is the only place in the app that makes a real or simulated robot move. It asks first, it watches the
controller's answer, and Stop cancels the movement. The 3D arm plays the same movement at the same time.
"""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from core.ros.joint_state_link import LinkError
from core.ros.trajectory_executor import (CANCELED, FAILED, IDLE, RUNNING, SENDING, SUCCEEDED)


class RunPanel(QtWidgets.QWidget):
    def __init__(self, executor_factory, get_result, plan_panel, parent=None):
        super().__init__(parent)
        self._factory, self._get_result, self.plan_panel = executor_factory, get_result, plan_panel
        self.executor = None
        self.model = None
        self.following = False
        self.confirm = True                          # tests switch this off
        self._seen_state = IDLE

        self.note = QtWidgets.QLabel(
            "Sends the plan from the Plan and preview tab to the robot's controller (for example the simulated UR5e "
            "in MoveIt). The robot must already be at the plan's start pose: use Follow robot to copy its pose, "
            "then turn Follow off.")
        self.note.setWordWrap(True)
        self.connect_button = QtWidgets.QPushButton("Connect to controller")
        self.connect_button.clicked.connect(self.connect_controller)
        self.run_button = QtWidgets.QPushButton("Run plan on robot")
        self.run_button.clicked.connect(self.run)
        self.stop_button = QtWidgets.QPushButton("STOP")
        self.stop_button.setStyleSheet("QPushButton:enabled {background:#c0392b; color:white; font-weight:bold;}")
        self.stop_button.clicked.connect(self.stop)
        self.bar = QtWidgets.QProgressBar()
        self.bar.setRange(0, 100)
        self.status_label = QtWidgets.QLabel("Not connected.")
        self.status_label.setWordWrap(True)
        layout = QtWidgets.QVBoxLayout(self)
        for w in (self.note, self.connect_button, self.run_button, self.stop_button, self.bar, self.status_label):
            layout.addWidget(w)
        layout.addStretch(1)

        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self.poll)
        self._update_enabled()

    def set_robot(self, model) -> None:
        self.model = model
        self._update_enabled()

    def set_following(self, on: bool) -> None:
        self.following = on
        self._update_enabled()

    def _update_enabled(self) -> None:
        connected = self.executor is not None
        busy = connected and self.executor.status().busy
        ready = connected and self.executor.ready
        self.connect_button.setEnabled(self.model is not None and not connected)
        self.run_button.setEnabled(ready and not busy and not self.following and self.model is not None)
        self.stop_button.setEnabled(busy)

    # ---- connection ------------------------------------------------------------
    def connect_controller(self) -> bool:
        if self.executor is not None:
            return True
        executor = self._factory()
        try:
            executor.start()
        except LinkError as err:
            self.status_label.setText(str(err))
            return False
        self.executor = executor
        self._timer.start()
        self.status_label.setText("Looking for the trajectory controller...")
        self._update_enabled()
        return True

    def disconnect_controller(self) -> None:
        self._timer.stop()
        if self.executor is not None:
            self.executor.cancel()
            self.executor.stop()
        self.executor = None
        self.bar.setValue(0)
        self.status_label.setText("Not connected.")
        self._update_enabled()

    # ---- running -----------------------------------------------------------------
    def run(self) -> bool:
        if self.executor is None or not self.executor.ready:
            self.status_label.setText("The controller is not ready yet.")
            return False
        result = self._get_result()
        if result is None or not result.success:
            self.status_label.setText("Plan a movement first (Go to point, Plan and preview, or Waypoints).")
            return False
        if self.confirm:
            answer = QtWidgets.QMessageBox.question(
                self, "Move the robot?",
                f"This sends a movement of {result.trajectory.duration:.1f} s to the robot's controller.\n"
                "Check that the area is clear. You can press STOP at any time.",
                QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.No)
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return False
        try:
            self.executor.execute(result.trajectory)
        except Exception as err:                     # ExecError and anything the controller layer raises
            self.status_label.setText(str(err))
            return False
        self.plan_panel.rewind()
        self.plan_panel.play()
        self._update_enabled()
        return True

    def stop(self) -> None:
        self.plan_panel.pause()
        if self.executor is not None:
            self.executor.cancel()
        self.status_label.setText("Stop sent.")
        self._update_enabled()

    def poll(self) -> None:
        if self.executor is None:
            return
        st = self.executor.status()
        self.bar.setValue(int(st.progress * 100))
        if st.state != self._seen_state or st.message:
            text = {IDLE: "Ready." if self.executor.ready else "Looking for the trajectory controller...",
                    SENDING: "Sending...", RUNNING: "Running...", SUCCEEDED: "Done.",
                    FAILED: "Failed.", CANCELED: "Stopped."}.get(st.state, st.state)
            self.status_label.setText(f"{text} {st.message}".strip())
        if st.state in (FAILED, CANCELED) and self._seen_state != st.state:
            self.plan_panel.pause()           # the real robot stopped, so the preview must not carry on
        self._seen_state = st.state
        self._update_enabled()
