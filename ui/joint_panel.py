"""Sliders for the movable joints, a tool-frame choice and the tool pose readout."""
from __future__ import annotations

import math
from functools import partial

from PySide6 import QtCore, QtGui, QtWidgets

from core.model.pose_utils import describe_pose, format_pose

SLIDER_STEPS = 1000
NO_ROBOT_TEXT = "Load a robot to see the tool pose."


class JointPanel(QtWidgets.QWidget):
    valuesChanged = QtCore.Signal()    # a joint value changed
    toolFrameChanged = QtCore.Signal()  # a different tool frame was chosen

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rows: dict[str, dict] = {}  # joint name -> {joint, slider, spin, lo, hi, angular}
        self.following = False            # True while the arm follows a running robot (sliders are read-only)

        self.rows_widget = QtWidgets.QWidget()
        self.grid = QtWidgets.QGridLayout(self.rows_widget)
        self.grid.setColumnStretch(1, 1)
        self.grid.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.rows_widget)

        self.zero_button = QtWidgets.QPushButton("Zero pose")
        self.zero_button.setToolTip("Put every joint at 0 (or the nearest value inside its limits)")
        self.zero_button.clicked.connect(self.reset)
        self.tool_combo = QtWidgets.QComboBox()
        self.tool_combo.currentIndexChanged.connect(lambda _=0: self.toolFrameChanged.emit())
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.zero_button)
        row.addWidget(QtWidgets.QLabel("Tool frame:"))
        row.addWidget(self.tool_combo, 1)

        self.pose_label = QtWidgets.QLabel(NO_ROBOT_TEXT)
        self.pose_label.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        self.pose_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.pose_label.setWordWrap(True)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(scroll, 1)
        layout.addLayout(row)
        layout.addWidget(self.pose_label)
        self.setEnabled(False)

    # ---- filling the panel -------------------------------------------------
    def clear(self) -> None:
        for r in self._rows.values():
            for key in ("label", "slider", "spin"):
                r[key].deleteLater()
        self._rows.clear()
        self.tool_combo.blockSignals(True)
        self.tool_combo.clear()
        self.tool_combo.blockSignals(False)
        self.pose_label.setText(NO_ROBOT_TEXT)
        self.following = False
        self.zero_button.setEnabled(True)
        self.setEnabled(False)

    def set_robot(self, model) -> None:
        self.clear()
        for i, joint in enumerate(model.movable_joints):
            self._add_row(i, joint)
        tips = model.tip_links
        names = tips + [link for link in model.links if link not in tips]
        default = "tool0" if "tool0" in model.links else (tips[0] if tips else model.base_link)
        self.tool_combo.blockSignals(True)
        self.tool_combo.addItems(names)
        self.tool_combo.setCurrentText(default)
        self.tool_combo.blockSignals(False)
        self.setEnabled(True)

    def _add_row(self, index: int, joint) -> None:
        angular = joint.type != "prismatic"
        lo = joint.lower if joint.lower is not None else -math.pi
        hi = joint.upper if joint.upper is not None else math.pi
        to_disp = math.degrees if angular else (lambda v: v)

        label = QtWidgets.QLabel(joint.name)
        slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        slider.setRange(0, SLIDER_STEPS)
        spin = QtWidgets.QDoubleSpinBox()
        spin.setDecimals(2 if angular else 4)
        spin.setSingleStep(1.0 if angular else 0.001)
        spin.setSuffix(" \u00b0" if angular else " m")
        spin.setRange(to_disp(lo), to_disp(hi))
        spin.setToolTip(f"{joint.name}: limits {to_disp(lo):.2f} to {to_disp(hi):.2f}" + (" deg" if angular else " m"))
        self._rows[joint.name] = dict(joint=joint, label=label, slider=slider, spin=spin, lo=lo, hi=hi, angular=angular)
        self.grid.addWidget(label, index, 0)
        self.grid.addWidget(slider, index, 1)
        self.grid.addWidget(spin, index, 2)
        self._write(joint.name, min(max(0.0, lo), hi))
        slider.valueChanged.connect(partial(self._on_slider, joint.name))
        spin.valueChanged.connect(partial(self._on_spin, joint.name))

    # ---- reading and writing values (SI units: radians and metres) ------------
    def values(self) -> dict[str, float]:
        out = {}
        for name, r in self._rows.items():
            v = r["spin"].value()
            out[name] = math.radians(v) if r["angular"] else v
        return out

    def set_value(self, name: str, value: float) -> None:
        """Set one joint (radians or metres); values outside the limits are held at the limit."""
        self._write(name, value)
        self.valuesChanged.emit()

    def set_values(self, values: dict[str, float]) -> None:
        """Set several joints at once (radians or metres). Unknown names are ignored. Emits one change."""
        known = [n for n in values if n in self._rows]
        if not known:
            return
        for name in known:
            self._write(name, values[name])
        self.valuesChanged.emit()

    def set_following(self, on: bool) -> None:
        """While following a real or simulated robot the sliders only show its angles; they cannot be dragged."""
        self.following = on
        for r in self._rows.values():
            r["slider"].setEnabled(not on)
            r["spin"].setEnabled(not on)
        self.zero_button.setEnabled(not on)

    def reset(self) -> None:
        for name, r in self._rows.items():
            self._write(name, min(max(0.0, r["lo"]), r["hi"]))
        self.valuesChanged.emit()

    def highlight(self, name: str) -> None:
        """Show which joint the keyboard teleop is moving (bold, orange). An empty name clears it."""
        for joint_name, r in self._rows.items():
            r["label"].setStyleSheet("font-weight: bold; color: #ff9f1c;" if joint_name == name else "")

    def tool_link(self) -> str:
        return self.tool_combo.currentText()

    def show_pose(self, matrix, frame: str) -> None:
        self.pose_label.setText(format_pose(describe_pose(matrix), frame, self.tool_link()))

    # ---- internals -------------------------------------------------------------
    def _write(self, name: str, value: float) -> None:
        r = self._rows[name]
        value = min(max(value, r["lo"]), r["hi"])
        pos = 0 if r["hi"] == r["lo"] else round((value - r["lo"]) / (r["hi"] - r["lo"]) * SLIDER_STEPS)
        r["slider"].blockSignals(True)
        r["spin"].blockSignals(True)
        r["slider"].setValue(pos)
        r["spin"].setValue(math.degrees(value) if r["angular"] else value)
        r["slider"].blockSignals(False)
        r["spin"].blockSignals(False)

    def _on_slider(self, name: str, pos: int) -> None:
        r = self._rows[name]
        value = r["lo"] + (r["hi"] - r["lo"]) * pos / SLIDER_STEPS
        r["spin"].blockSignals(True)
        r["spin"].setValue(math.degrees(value) if r["angular"] else value)
        r["spin"].blockSignals(False)
        self.valuesChanged.emit()

    def _on_spin(self, name: str, _display_value: float) -> None:
        r = self._rows[name]
        value = self.values()[name]
        pos = 0 if r["hi"] == r["lo"] else round((value - r["lo"]) / (r["hi"] - r["lo"]) * SLIDER_STEPS)
        r["slider"].blockSignals(True)
        r["slider"].setValue(pos)
        r["slider"].blockSignals(False)
        self.valuesChanged.emit()
