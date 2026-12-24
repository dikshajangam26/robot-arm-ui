"""The Waypoints dock: a list of poses the arm should pass through, one after the other.

'Plan path' makes one smooth movement through all of them and hands it to the Plan and preview panel to play.
Nothing moves a real robot from here.
"""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from core.backend import BackendError
from core.path import Waypoint, plan_path


class WaypointPanel(QtWidgets.QWidget):
    waypointsChanged = QtCore.Signal(list)      # list of (x, y, z) tool positions in metres, for the 3D view
    pathPlanned = QtCore.Signal(object)         # list of (x, y, z) along the planned path, or None

    def __init__(self, get_joints, get_tool_link, get_backend, plan_panel, goto_panel, parent=None):
        super().__init__(parent)
        self._get_joints, self._get_tool_link, self._get_backend = get_joints, get_tool_link, get_backend
        self.plan_panel, self.goto_panel = plan_panel, goto_panel
        self.model = None
        self.following = False
        self.waypoints: list[Waypoint] = []
        self.plan_result = None

        self.list = QtWidgets.QListWidget()
        self.list.setDragDropMode(QtWidgets.QAbstractItemView.DragDropMode.InternalMove)
        self.list.model().rowsMoved.connect(self._on_reordered)
        self.list.itemDoubleClicked.connect(self.show_selected)
        self.list.setToolTip("Drag to reorder. Double-click a waypoint to put the arm there.")
        self.add_button = QtWidgets.QPushButton("Add current pose")
        self.add_button.clicked.connect(self.add_current)
        self.add_point_button = QtWidgets.QPushButton("Add Go to point target")
        self.add_point_button.setToolTip("Solve the point typed in the Go to point tab and add the pose that reaches it.")
        self.add_point_button.clicked.connect(self.add_goto_target)
        self.up_button = QtWidgets.QPushButton("Up")
        self.up_button.clicked.connect(lambda: self.move_selected(-1))
        self.down_button = QtWidgets.QPushButton("Down")
        self.down_button.clicked.connect(lambda: self.move_selected(1))
        self.remove_button = QtWidgets.QPushButton("Remove")
        self.remove_button.clicked.connect(self.remove_selected)
        self.clear_button = QtWidgets.QPushButton("Clear")
        self.clear_button.clicked.connect(self.clear)
        self.loop_box = QtWidgets.QCheckBox("Loop (go back to the first)")
        self.straight_box = QtWidgets.QCheckBox("Straight lines for the tool")
        self.straight_box.setToolTip("On: the tool tip travels in straight lines between waypoints (slower to plan).\n"
                                     "Off: each joint moves smoothly, the tip may curve.")
        self.plan_button = QtWidgets.QPushButton("Plan path and preview")
        self.plan_button.clicked.connect(self.plan)
        self.result_label = QtWidgets.QLabel("Open a robot, move it, and add poses.")
        self.result_label.setWordWrap(True)

        row1, row2 = QtWidgets.QHBoxLayout(), QtWidgets.QHBoxLayout()
        for b in (self.up_button, self.down_button, self.remove_button, self.clear_button):
            row2.addWidget(b)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.list, 1)
        layout.addWidget(self.add_button)
        layout.addWidget(self.add_point_button)
        layout.addLayout(row2)
        layout.addWidget(self.loop_box)
        layout.addWidget(self.straight_box)
        layout.addWidget(self.plan_button)
        layout.addWidget(self.result_label)
        self._update_enabled()

    # ---- state ------------------------------------------------------------
    def set_robot(self, model) -> None:
        self.model = model
        self.clear()
        self.result_label.setText("Move the arm with the sliders, then press Add current pose." if model
                                  else "Open a robot first.")
        self._update_enabled()

    def set_following(self, on: bool) -> None:
        self.following = on
        self._update_enabled()

    def _update_enabled(self) -> None:
        live = self.model is not None and not self.following
        for w in (self.add_button, self.add_point_button):
            w.setEnabled(live)
        has = bool(self.waypoints)
        for w in (self.up_button, self.down_button, self.remove_button, self.clear_button):
            w.setEnabled(has and live)
        self.plan_button.setEnabled(live and len(self.waypoints) >= 2)
        self.loop_box.setEnabled(live)
        self.straight_box.setEnabled(live)

    def set_waypoints(self, waypoints: list) -> None:
        self.waypoints = list(waypoints)
        self._refresh()

    def _refresh(self, select: int | None = None) -> None:
        self.list.clear()
        for i, w in enumerate(self.waypoints):
            self.list.addItem(f"{i + 1}. {w.name}")
        if select is not None and 0 <= select < len(self.waypoints):
            self.list.setCurrentRow(select)
        self.plan_result = None
        self.pathPlanned.emit(None)
        self._emit_markers()
        self._update_enabled()

    def _emit_markers(self) -> None:
        points = []
        if self.model is not None:
            link = self._get_tool_link()
            backend = self._get_backend()
            try:
                points = [tuple(backend.forward_kinematics(w.joints, link)[:3, 3]) for w in self.waypoints]
            except BackendError:
                points = []
        self.waypointsChanged.emit(points)

    def _next_name(self) -> str:
        used = {w.name for w in self.waypoints}
        n = len(self.waypoints) + 1
        while f"Point {n}" in used:
            n += 1
        return f"Point {n}"

    # ---- editing ------------------------------------------------------------
    def add_current(self) -> bool:
        if self.model is None or self.following:
            return False
        self.waypoints.append(Waypoint(self._next_name(), dict(self._get_joints())))
        self._refresh(len(self.waypoints) - 1)
        self.result_label.setText(f"Added '{self.waypoints[-1].name}'.")
        return True

    def add_goto_target(self) -> bool:
        result = self.goto_panel.solve()
        if result is None:
            self.result_label.setText("Could not add the target: " + self.goto_panel.result_label.text())
            return False
        self.waypoints.append(Waypoint(self._next_name(), dict(result.joints)))
        self._refresh(len(self.waypoints) - 1)
        self.result_label.setText(f"Added '{self.waypoints[-1].name}' (the pose that reaches the target point).")
        return True

    def _row(self) -> int:
        return self.list.currentRow()

    def remove_selected(self) -> None:
        row = self._row()
        if 0 <= row < len(self.waypoints):
            del self.waypoints[row]
            self._refresh(min(row, len(self.waypoints) - 1))

    def move_selected(self, delta: int) -> None:
        row = self._row()
        new = row + delta
        if 0 <= row < len(self.waypoints) and 0 <= new < len(self.waypoints):
            self.waypoints[row], self.waypoints[new] = self.waypoints[new], self.waypoints[row]
            self._refresh(new)

    def clear(self) -> None:
        self.waypoints = []
        self._refresh()

    def _on_reordered(self, *_args) -> None:
        names = [self.list.item(i).text().split(". ", 1)[-1] for i in range(self.list.count())]
        by_name = {w.name: w for w in self.waypoints}
        if sorted(names) == sorted(by_name):
            self.waypoints = [by_name[n] for n in names]
            QtCore.QTimer.singleShot(0, lambda: self._refresh(self._row()))

    def show_selected(self, *_args) -> None:
        row = self._row()
        if self.following or not 0 <= row < len(self.waypoints):
            return
        self.plan_panel.stop()
        self.plan_panel.jointsRequested.emit(dict(self.waypoints[row].joints))

    # ---- planning -------------------------------------------------------------
    def plan(self) -> bool:
        """Plan one movement through all the waypoints and play it in the 3D view."""
        if self.model is None or self.following or len(self.waypoints) < 2:
            return False
        backend, link = self._get_backend(), self._get_tool_link()
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            result = plan_path(backend, self.model, link, self.waypoints, self.loop_box.isChecked(),
                               self.straight_box.isChecked())
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if not result.success:
            self.plan_result = None
            self.result_label.setText(f"[{backend.name}] {result.message}")
            self.pathPlanned.emit(None)
            return False
        self.plan_result = result
        self.result_label.setText(f"[{backend.name}] {result.message}")
        self._emit_line(result, backend, link)
        self.plan_panel.show_plan(result, result.message, play=True)
        return True

    def _emit_line(self, result, backend, link) -> None:
        t = result.trajectory
        step = max(1, len(t.times) // 150)
        try:
            pts = [tuple(backend.forward_kinematics(t.point(i), link)[:3, 3]) for i in range(0, len(t.times), step)]
            pts.append(tuple(backend.forward_kinematics(t.point(len(t.times) - 1), link)[:3, 3]))
        except BackendError:
            pts = None
        self.pathPlanned.emit(pts)
