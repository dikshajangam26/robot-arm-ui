"""The Teleop dock: drive the arm with the keyboard (see core/teleop.py for what each key does).

The panel listens for key presses anywhere in the main window (except while you are typing in a
text or number box), keeps the set of keys that are held down, and moves the arm 40 times a second
while at least one movement key is held.
"""
from __future__ import annotations

import time

from PySide6 import QtCore, QtGui, QtWidgets

from core.teleop import (FRAME_BASE, FRAME_TOOL, HELD_KEYS, HELP_TEXT, MODE_JOINT, MODE_TOOL,
                         TeleopController, normalise_key)

TICK_MS = 25
TYPING_WIDGETS = (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox, QtWidgets.QPlainTextEdit, QtWidgets.QTextEdit)


class TeleopPanel(QtWidgets.QWidget):
    jointsRequested = QtCore.Signal(dict)   # new joint values; the main window applies them
    homeRequested = QtCore.Signal()         # the H key
    selectedJointChanged = QtCore.Signal(str)  # name of the joint the keys now move ("" in tool mode)

    def __init__(self, get_joints, get_tool_link, get_backend, parent=None):
        super().__init__(parent)
        self._get_joints, self._get_tool_link, self._get_backend = get_joints, get_tool_link, get_backend
        self.controller = TeleopController()
        self.model = None
        self.following = False
        self._held: set[str] = set()
        self._last_tick = time.monotonic()

        self.on_box = QtWidgets.QCheckBox("Keyboard teleop on")
        self.on_box.setChecked(True)
        self.on_box.toggled.connect(self._on_toggled)
        self.stop_button = QtWidgets.QPushButton("STOP")
        self.stop_button.setCheckable(True)
        self.stop_button.setToolTip("Freeze the keys (Space). Press again to continue.")
        self.stop_button.setStyleSheet("QPushButton:checked { background: #c0392b; color: white; font-weight: bold; }")
        self.stop_button.toggled.connect(self._on_stop_button)

        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItem("Joint: one joint at a time", MODE_JOINT)
        self.mode_combo.addItem("Tool: move / turn the hand", MODE_TOOL)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_combo)
        self.joint_combo = QtWidgets.QComboBox()
        self.joint_combo.currentIndexChanged.connect(self._on_joint_combo)
        self.frame_combo = QtWidgets.QComboBox()
        self.frame_combo.addItem("Base axes", FRAME_BASE)
        self.frame_combo.addItem("Tool axes", FRAME_TOOL)
        self.frame_combo.setToolTip("Tool mode: move along the robot's base axes, or along the axes of the tool itself")
        self.frame_combo.currentIndexChanged.connect(
            lambda _=0: setattr(self.controller.state, "frame", self.frame_combo.currentData()))

        st = self.controller.state
        self.joint_speed = self._spin(1, 180, st.joint_speed_deg, " \u00b0/s", self._set_joint_speed)
        self.tool_speed = self._spin(5, 500, st.tool_speed_mm, " mm/s", self._set_tool_speed)
        self.turn_speed = self._spin(1, 180, st.tool_turn_deg, " \u00b0/s", self._set_turn_speed)
        self.scale_label = QtWidgets.QLabel("x1.00")

        form = QtWidgets.QFormLayout()
        form.addRow("Mode", self.mode_combo)
        form.addRow("Joint", self.joint_combo)
        form.addRow("Move along", self.frame_combo)
        form.addRow("Joint speed", self.joint_speed)
        form.addRow("Tool speed", self.tool_speed)
        form.addRow("Turn speed", self.turn_speed)
        form.addRow("Faster / slower (+ -)", self.scale_label)

        self.status = QtWidgets.QLabel("")
        self.status.setWordWrap(True)
        self.help = QtWidgets.QLabel(HELP_TEXT)
        self.help.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        self.help.setStyleSheet("color: gray;")

        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.on_box, 1)
        top.addWidget(self.stop_button)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(top)
        layout.addLayout(form)
        layout.addWidget(self.status)
        layout.addWidget(self.help)
        layout.addStretch(1)

        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(TICK_MS)
        self.timer.timeout.connect(self._tick)
        self.setEnabled(False)
        QtWidgets.QApplication.instance().installEventFilter(self)
        self._refresh_status()

    @staticmethod
    def _spin(lo, hi, value, suffix, slot):
        box = QtWidgets.QDoubleSpinBox()
        box.setRange(lo, hi)
        box.setValue(value)
        box.setSuffix(suffix)
        box.setDecimals(0)
        box.valueChanged.connect(slot)
        return box

    def _set_joint_speed(self, v):
        self.controller.state.joint_speed_deg = v

    def _set_tool_speed(self, v):
        self.controller.state.tool_speed_mm = v

    def _set_turn_speed(self, v):
        self.controller.state.tool_turn_deg = v

    # ---- robot and state changes ----------------------------------------------------
    def set_robot(self, model) -> None:
        self.release_keys()
        self.model = model
        self.joint_combo.blockSignals(True)
        self.joint_combo.clear()
        if model is not None:
            for i, joint in enumerate(model.movable_joints, start=1):
                self.joint_combo.addItem(f"{i}: {joint.name}" if i <= 9 else joint.name, joint.name)
        self.joint_combo.blockSignals(False)
        self.controller.state.joint_index = 0
        self.controller.state.paused = False
        self.stop_button.blockSignals(True)
        self.stop_button.setChecked(False)
        self.stop_button.blockSignals(False)
        self._update_enabled()
        self._sync_widgets()
        self._refresh_status()

    def set_following(self, on: bool) -> None:
        """While the arm copies a running robot the keys must not fight it."""
        self.following = on
        self.release_keys()
        self._update_enabled()
        self._refresh_status()

    def _update_enabled(self) -> None:
        self.setEnabled(self.model is not None and not self.following)

    @property
    def active(self) -> bool:
        return (self.model is not None and not self.following and self.on_box.isChecked()
                and not self.controller.state.paused)

    def _sync_widgets(self) -> None:
        st = self.controller.state
        for combo, data in ((self.mode_combo, st.mode), (self.frame_combo, st.frame)):
            combo.blockSignals(True)
            combo.setCurrentIndex(max(0, combo.findData(data)))
            combo.blockSignals(False)
        self.joint_combo.blockSignals(True)
        if self.joint_combo.count():
            self.joint_combo.setCurrentIndex(min(st.joint_index, self.joint_combo.count() - 1))
        self.joint_combo.blockSignals(False)
        self.stop_button.blockSignals(True)
        self.stop_button.setChecked(st.paused)
        self.stop_button.blockSignals(False)
        self.scale_label.setText(f"x{st.scale:.2f}")
        self.joint_combo.setEnabled(st.mode == MODE_JOINT)
        self.frame_combo.setEnabled(st.mode == MODE_TOOL)
        selected = ""
        if self.model is not None and st.mode == MODE_JOINT and self.joint_combo.count():
            selected = self.joint_combo.currentData() or ""
        self.selectedJointChanged.emit(selected if self.on_box.isChecked() and not self.following else "")

    def _on_toggled(self, on: bool) -> None:
        self.release_keys()
        self._sync_widgets()
        self._refresh_status()

    def _on_stop_button(self, checked: bool) -> None:
        self.controller.state.paused = checked
        self.release_keys()
        self._refresh_status(" STOPPED. Press Space to continue." if checked else "Teleop is on again.")

    def _on_mode_combo(self, _=0) -> None:
        self.controller.state.mode = self.mode_combo.currentData()
        self._sync_widgets()
        self._refresh_status()

    def _on_joint_combo(self, _=0) -> None:
        self.controller.state.joint_index = max(0, self.joint_combo.currentIndex())
        self._sync_widgets()
        self._refresh_status()

    def _refresh_status(self, extra: str = "") -> None:
        st = self.controller.state
        if self.model is None:
            text = "Load a robot to use the keyboard."
        elif self.following:
            text = "The arm is copying the running robot. Switch off 'Follow robot' to use the keys."
        elif not self.on_box.isChecked():
            text = "Keyboard teleop is off."
        elif st.paused:
            text = "STOPPED. Press Space to continue."
        elif st.mode == MODE_JOINT and self.joint_combo.count():
            text = f"Joint mode: A / D move {self.joint_combo.currentData()}."
        else:
            text = "Tool mode: W S A D Q E move the hand, U O I K J L turn it."
        self.status.setText(f"{text}\n{extra.strip()}" if extra.strip() else text)

    # ---- keys -------------------------------------------------------------------------
    def eventFilter(self, obj, event) -> bool:
        kind = event.type()
        if kind in (QtCore.QEvent.Type.WindowDeactivate, QtCore.QEvent.Type.ApplicationDeactivate):
            self.release_keys()           # a key released in another window would never reach us
            return False
        if kind not in (QtCore.QEvent.Type.KeyPress, QtCore.QEvent.Type.KeyRelease):
            return False
        if not self.active and not (self.controller.state.paused and self._wants_resume(event)):
            return False
        if not self._ours(event):
            return False
        if event.isAutoRepeat():
            return True                   # the held state is already known; swallow repeats
        key = normalise_key(QtGui.QKeySequence(event.key()).toString())
        if kind == QtCore.QEvent.Type.KeyPress:
            return self.key_down(key)
        return self.key_up(key)

    def _wants_resume(self, event) -> bool:
        return self.model is not None and not self.following and self.on_box.isChecked() and \
            event.key() in (QtCore.Qt.Key.Key_Space, QtCore.Qt.Key.Key_Escape)

    def _ours(self, event) -> bool:
        """Only keys meant for the main window, never ones typed into a text or number box."""
        if not self.window().isActiveWindow() or QtWidgets.QApplication.activeModalWidget() is not None:
            return False
        if event.modifiers() & (QtCore.Qt.KeyboardModifier.ControlModifier | QtCore.Qt.KeyboardModifier.AltModifier
                                | QtCore.Qt.KeyboardModifier.MetaModifier):
            return False
        focus = QtWidgets.QApplication.focusWidget()
        if isinstance(focus, TYPING_WIDGETS):
            return False
        if isinstance(focus, QtWidgets.QComboBox) and focus.isEditable():
            return False
        key = normalise_key(QtGui.QKeySequence(event.key()).toString())
        return key in HELD_KEYS or key in {"SPACE", "ESC", "M", "H", "+", "-"} or (len(key) == 1 and key in "123456789")

    def key_down(self, key: str) -> bool:
        """A key went down. Returns True when the teleop used it."""
        names = [j.name for j in self.model.movable_joints] if self.model is not None else []
        if key in HELD_KEYS:
            if self.controller.state.paused:
                return True
            if key not in self._held:
                self._held.add(key)
                self._last_tick = time.monotonic() - TICK_MS / 1000.0   # the first step is one tick long
                if not self.timer.isActive():
                    self.timer.start()
                self._tick()              # react at once, not after the first timer tick
            return True
        result = self.controller.press(key, names)
        if not result.message and not result.action:
            return False
        if self.controller.state.paused:
            self.release_keys()
        if result.action == "home":
            self.homeRequested.emit()
        self._sync_widgets()
        self._refresh_status(result.message)
        return True

    def key_up(self, key: str) -> bool:
        if key in self._held:
            self._held.discard(key)
            if not self._held:
                self.timer.stop()
                self._refresh_status()
            return True
        return key in {"SPACE", "ESC", "M", "H", "+", "-"} or key in list("123456789")

    def release_keys(self) -> None:
        self._held.clear()
        self.timer.stop()

    def _tick(self) -> None:
        now = time.monotonic()
        dt, self._last_tick = now - self._last_tick, now
        if not self.active or self.model is None:
            self.release_keys()
            return
        backend = self._get_backend()
        result = self.controller.step(dt, self._held, self.model, backend, self._get_tool_link(), self._get_joints())
        if result.joints is not None:
            self.jointsRequested.emit(result.joints)
        if result.message:
            self._refresh_status(result.message)
        elif result.joints is not None:
            self._refresh_status("")
