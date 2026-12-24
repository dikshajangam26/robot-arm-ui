"""The Plan dock (Step 12): choose a start and a goal, ask the backend for a motion, and watch it play.

Nothing here moves a real robot. The arm drawn in the 3D view is the only thing that moves.
"""
from __future__ import annotations

import time

from PySide6 import QtCore, QtWidgets

from core.backend import BackendError
from core.planning import describe_pose_short, joint_distance, sample

TICK_MS = 33
SLIDER_STEPS = 1000


class PlanPanel(QtWidgets.QWidget):
    jointsRequested = QtCore.Signal(dict)     # the pose to draw now (the main window applies it)
    playingChanged = QtCore.Signal(bool)      # True while the preview is playing: the window locks the sliders

    def __init__(self, get_joints, get_backend, parent=None):
        super().__init__(parent)
        self._get_joints, self._get_backend = get_joints, get_backend
        self.model = None
        self.following = False
        self.start: dict | None = None
        self.goal: dict | None = None
        self.result = None
        self._t = 0.0
        self._last = time.monotonic()
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(TICK_MS)
        self._timer.timeout.connect(self._tick)

        self.start_label = QtWidgets.QLabel("Start: not set")
        self.goal_label = QtWidgets.QLabel("Goal: not set")
        for label in (self.start_label, self.goal_label):
            label.setWordWrap(True)
        self.set_start_button = QtWidgets.QPushButton("Use current pose as Start")
        self.set_goal_button = QtWidgets.QPushButton("Use current pose as Goal")
        self.set_start_button.clicked.connect(lambda: self.capture("start"))
        self.set_goal_button.clicked.connect(lambda: self.capture("goal"))

        self.plan_button = QtWidgets.QPushButton("Plan")
        self.plan_button.setToolTip("Ask the selected backend (Local or MoveIt) for a motion from Start to Goal. Nothing moves yet.")
        self.plan_button.clicked.connect(self.plan)
        self.result_label = QtWidgets.QLabel("Set a Start and a Goal, then press Plan.")
        self.result_label.setWordWrap(True)

        self.play_button = QtWidgets.QPushButton("Play")
        self.play_button.clicked.connect(self.toggle_play)
        self.rewind_button = QtWidgets.QPushButton("Back to Start")
        self.rewind_button.clicked.connect(self.rewind)
        self.loop_box = QtWidgets.QCheckBox("Loop")
        self.speed_combo = QtWidgets.QComboBox()
        for text, factor in (("0.25x", 0.25), ("0.5x", 0.5), ("1x", 1.0), ("2x", 2.0)):
            self.speed_combo.addItem(text, factor)
        self.speed_combo.setCurrentIndex(2)
        self.timeline = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.timeline.setRange(0, SLIDER_STEPS)
        self.timeline.valueChanged.connect(self._on_scrub)
        self.time_label = QtWidgets.QLabel("0.00 / 0.00 s")

        form = QtWidgets.QFormLayout()
        form.addRow(self.start_label)
        form.addRow(self.set_start_button)
        form.addRow(self.goal_label)
        form.addRow(self.set_goal_button)
        play_row = QtWidgets.QHBoxLayout()
        for w in (self.play_button, self.rewind_button, self.loop_box, self.speed_combo):
            play_row.addWidget(w)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.plan_button)
        layout.addWidget(self.result_label)
        layout.addWidget(self.timeline)
        layout.addWidget(self.time_label)
        layout.addLayout(play_row)
        layout.addStretch(1)
        self._update_enabled()

    # ---- public --------------------------------------------------------------------------
    def set_robot(self, model) -> None:
        self.stop()
        self.model = model
        self.start = self.goal = self.result = None
        self._t = 0.0
        self._refresh_labels()
        self.result_label.setText("Set a Start and a Goal, then press Plan." if model else "Open a robot first.")
        self._update_timeline()
        self._update_enabled()

    def set_following(self, on: bool) -> None:
        if on:
            self.stop()
        self.following = on
        self._update_enabled()

    def capture(self, which: str) -> None:
        if self.model is None:
            return
        values = dict(self._get_joints())
        setattr(self, which, values)
        self.result = None           # the old plan no longer matches
        self.stop()
        self._t = 0.0
        self._update_timeline()
        self._refresh_labels()
        self.result_label.setText("Press Plan." if self.start and self.goal else "Now set the other pose.")
        self._update_enabled()

    def plan_between(self, start: dict, goal: dict, play: bool = True) -> bool:
        """Set both poses, plan, and (if it worked) start the preview. Used by the Go to point panel."""
        if self.model is None or self.following:
            return False
        self.start, self.goal = dict(start), dict(goal)
        self.result = None
        self._refresh_labels()
        ok = self.plan()
        if ok and play:
            self.play()
        return ok

    def show_plan(self, result, label: str, play: bool = True) -> bool:
        """Use a plan made elsewhere (for example a path through waypoints): show it, and play it from its start."""
        if self.model is None or self.following or result is None or not result.success:
            return False
        self.stop()
        t = result.trajectory
        self.start, self.goal = t.point(0), t.point(len(t.times) - 1)
        self.result = result
        self._t = 0.0
        self._refresh_labels()
        self.result_label.setText(label)
        self._update_timeline()
        self._update_enabled()
        self._show(0.0)
        if play:
            self.play()
        return True

    def plan(self) -> bool:
        """Ask the backend for a motion. Returns True when there is a plan to play."""
        if self.model is None or self.start is None or self.goal is None:
            return False
        self.stop()
        backend = self._get_backend()
        if joint_distance(self.start, self.goal) < 1e-6:
            self.result = None
            self.result_label.setText("Start and Goal are the same pose. Move the arm and set the Goal again.")
            self._update_enabled()
            return False
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            result = backend.plan_to_joints(self.start, self.goal)
        except BackendError as err:
            self.result = None
            self.result_label.setText(f"Could not plan: {err}")
            return False
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
            self._update_enabled()
        if not result.success:
            self.result = None
            self.result_label.setText(f"No plan: {result.message}")
            return False
        self.result = result
        self._t = 0.0
        self.result_label.setText(f"[{backend.name}] {result.message}")
        self._update_timeline()
        self._update_enabled()
        self._show(0.0)
        return True

    def toggle_play(self) -> None:
        if self._timer.isActive():
            self.pause()
        else:
            self.play()

    def play(self) -> None:
        if self.result is None or self.following:
            return
        if self._t >= self.result.trajectory.duration:
            self._t = 0.0
        self._last = time.monotonic()
        self._timer.start()
        self.play_button.setText("Pause")
        self.playingChanged.emit(True)

    def pause(self) -> None:
        if self._timer.isActive():
            self._timer.stop()
            self.play_button.setText("Play")
            self.playingChanged.emit(False)

    def stop(self) -> None:
        self.pause()

    def rewind(self) -> None:
        """Stop and put the arm back at the Start pose."""
        self.stop()
        self._t = 0.0
        self._update_timeline()
        if self.result is not None:
            self._show(0.0)
        elif self.start is not None:
            self.jointsRequested.emit(dict(self.start))

    @property
    def playing(self) -> bool:
        return self._timer.isActive()

    # ---- internals -----------------------------------------------------------------------
    def _tick(self) -> None:
        now = time.monotonic()
        dt = min(now - self._last, 0.2) * self.speed_combo.currentData()
        self._last = now
        self.advance(dt)

    def advance(self, dt: float) -> None:
        """Move the preview forward by `dt` seconds of plan time (also used by the tests)."""
        if self.result is None:
            return
        end = self.result.trajectory.duration
        self._t += dt
        if self._t >= end:
            if self.loop_box.isChecked() and self._timer.isActive():
                self._t = 0.0
            else:
                self._t = end
                self.pause()
        self._update_timeline()
        self._show(self._t)

    def _show(self, t: float) -> None:
        if self.result is None:
            return
        self.jointsRequested.emit(sample(self.result.trajectory, t))
        self.time_label.setText(f"{t:.2f} / {self.result.trajectory.duration:.2f} s")

    def _on_scrub(self, value: int) -> None:
        if self.result is None or self._updating_timeline:
            return
        self.pause()
        self._t = self.result.trajectory.duration * value / SLIDER_STEPS
        self._show(self._t)

    _updating_timeline = False

    def _update_timeline(self) -> None:
        self._updating_timeline = True
        try:
            if self.result is None:
                self.timeline.setValue(0)
                self.time_label.setText("0.00 / 0.00 s")
            else:
                d = self.result.trajectory.duration
                self.timeline.setValue(int(round(SLIDER_STEPS * (self._t / d if d > 0 else 0))))
        finally:
            self._updating_timeline = False

    def _refresh_labels(self) -> None:
        angular = {j.name for j in self.model.movable_joints if j.type != "prismatic"} if self.model else None
        for label, name, values in ((self.start_label, "Start", self.start), (self.goal_label, "Goal", self.goal)):
            label.setText(f"{name}: {describe_pose_short(values, angular)}" if values else f"{name}: not set")

    def _update_enabled(self) -> None:
        have_robot = self.model is not None and not self.following
        self.set_start_button.setEnabled(have_robot)
        self.set_goal_button.setEnabled(have_robot)
        self.plan_button.setEnabled(have_robot and self.start is not None and self.goal is not None)
        has_plan = have_robot and self.result is not None
        for w in (self.play_button, self.timeline, self.loop_box, self.speed_combo):
            w.setEnabled(has_plan)
        self.rewind_button.setEnabled(have_robot and (self.result is not None or self.start is not None))
