"""The Go to point dock: type where the tool should be and the arm moves there.

It asks the selected backend for inverse kinematics (the joint angles that put the tool at the point),
plans a motion to them, and plays it in the 3D view with the Plan and preview panel. Nothing moves a real robot.
"""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from core.backend import BackendError
from core.goto import reach_point

MAX_MM = 3000.0


class GotoPanel(QtWidgets.QWidget):
    targetChanged = QtCore.Signal(object)     # (x, y, z) in metres, or None to hide the marker
    pickModeChanged = QtCore.Signal(bool)     # 'Click in the 3D view' switched on or off

    def __init__(self, get_joints, get_tool_link, get_backend, get_pose, plan_panel, parent=None):
        super().__init__(parent)
        self._get_joints, self._get_tool_link, self._get_backend = get_joints, get_tool_link, get_backend
        self._get_pose, self.plan_panel = get_pose, plan_panel
        self.model = None
        self.following = False

        self.boxes = {}
        form = QtWidgets.QFormLayout()
        for axis in "xyz":
            box = QtWidgets.QDoubleSpinBox()
            box.setRange(-MAX_MM, MAX_MM)
            box.setDecimals(1)
            box.setSingleStep(10.0)
            box.setSuffix(" mm")
            box.valueChanged.connect(self._on_edit)
            self.boxes[axis] = box
            form.addRow(f"{axis.upper()}:", box)
        self.keep_box = QtWidgets.QCheckBox("Keep tool orientation")
        self.keep_box.setChecked(True)
        self.keep_box.setToolTip("On: the hand stays turned the way it is now. Off: the planner may turn the hand "
                                 "(for example point it down) to reach the point.")
        self.pick_box = QtWidgets.QCheckBox("Click in the 3D view to pick the point")
        self.pick_box.setToolTip("Then click the floor, or on an object, in the 3D view. A short click picks; "
                                 "dragging still turns the camera.")
        self.pick_box.toggled.connect(self.pickModeChanged)
        self.here_button = QtWidgets.QPushButton("Fill with current tool position")
        self.here_button.clicked.connect(self.fill_current)
        self.go_button = QtWidgets.QPushButton("Go to point")
        self.go_button.clicked.connect(self.go)
        self.frame_label = QtWidgets.QLabel("")
        self.frame_label.setWordWrap(True)
        self.result_label = QtWidgets.QLabel("Open a robot first.")
        self.result_label.setWordWrap(True)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.frame_label)
        layout.addLayout(form)
        layout.addWidget(self.keep_box)
        layout.addWidget(self.pick_box)
        layout.addWidget(self.here_button)
        layout.addWidget(self.go_button)
        layout.addWidget(self.result_label)
        layout.addStretch(1)
        self._update_enabled()

    def set_robot(self, model) -> None:
        self.model = model
        self.targetChanged.emit(None)
        if model is None:
            self.frame_label.setText("")
            self.result_label.setText("Open a robot first.")
        else:
            self.frame_label.setText(f"Point in the robot's base frame ('{model.base_link}'), Z up.")
            self.result_label.setText("Type a point (or fill it from the current tool position), then press Go.")
        self._update_enabled()

    def set_following(self, on: bool) -> None:
        self.following = on
        self._update_enabled()

    def point_m(self) -> tuple:
        return tuple(self.boxes[a].value() / 1000.0 for a in "xyz")

    def set_point_m(self, point) -> None:
        for a, v in zip("xyz", point):
            self.boxes[a].blockSignals(True)
            self.boxes[a].setValue(float(v) * 1000.0)
            self.boxes[a].blockSignals(False)
        self._on_edit()

    def fill_current(self) -> None:
        if self.model is None:
            return
        try:
            pose = self._get_pose()
        except BackendError as err:
            self.result_label.setText(str(err))
            return
        if pose is not None:
            self.set_point_m(pose[:3, 3])

    def solve(self):
        """Joint values for the typed point (a GotoResult), or None after showing a message. Moves nothing."""
        if self.model is None or self.following:
            return None
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            result = reach_point(self._get_backend(), self._get_tool_link(), self.point_m(), dict(self._get_joints()),
                                 self.keep_box.isChecked())
        except BackendError as err:
            self.result_label.setText(f"Could not solve: {err}")
            return None
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if not result.success:
            self.result_label.setText(result.message)
            return None
        return result

    def on_picked(self, x: float, y: float, z: float) -> None:
        """A click in the 3D view (pick mode): use that spot, and move the marker there."""
        if self.model is None or self.following:
            return
        self.set_point_m((x, y, z))
        self.result_label.setText(f"Picked ({x * 1000:.0f}, {y * 1000:.0f}, {z * 1000:.0f}) mm. Press Go to point.")

    def go(self) -> bool:
        """Solve for the point, then plan and play the movement. Returns True when the arm is on its way."""
        result = self.solve()
        if result is None:
            return False
        link = self._get_tool_link()
        backend = self._get_backend()
        current = dict(self._get_joints())
        if not self.plan_panel.plan_between(current, result.joints, play=True):
            self.result_label.setText("The point is reachable, but the movement could not be planned: "
                                      + self.plan_panel.result_label.text())
            return False
        self.result_label.setText(f"[{backend.name}] Moving the tool '{link}' to the point. "
                                  + self.plan_panel.result_label.text())
        return True

    def _on_edit(self, *_) -> None:
        self.targetChanged.emit(self.point_m() if self.model is not None else None)

    def _update_enabled(self) -> None:
        ok = self.model is not None and not self.following
        for w in (*self.boxes.values(), self.keep_box, self.pick_box, self.here_button, self.go_button):
            w.setEnabled(ok)
