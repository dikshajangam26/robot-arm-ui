"""The Obstacles dock: boxes, spheres and cylinders that the MoveIt planner must keep clear of.

They are drawn in the 3D view and sent to MoveIt's planning scene when the MoveIt backend is connected.
The Local backend does not know about them, and the panel says so.
"""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from core.scene import DIM_NAMES, Obstacle, SceneError, unique_name


class ObstaclePanel(QtWidgets.QWidget):
    obstaclesChanged = QtCore.Signal(list)

    def __init__(self, get_backend_name, sync, parent=None):
        super().__init__(parent)
        self._get_backend_name, self._sync = get_backend_name, sync
        self.obstacles: list[Obstacle] = []
        self.model = None

        self.kind = QtWidgets.QComboBox()
        self.kind.addItems(["box", "sphere", "cylinder"])
        self.kind.currentTextChanged.connect(self._on_kind)
        self.name_edit = QtWidgets.QLineEdit()
        self.name_edit.setPlaceholderText("name (optional)")
        self.pos = [self._spin(-5000, 5000, 0) for _ in range(3)]
        self.size = [self._spin(5, 5000, 100) for _ in range(3)]
        self.size_labels = [QtWidgets.QLabel("") for _ in range(3)]
        form = QtWidgets.QFormLayout()
        form.addRow("Kind:", self.kind)
        form.addRow("Name:", self.name_edit)
        for axis, box in zip("XYZ", self.pos):
            form.addRow(f"Centre {axis}:", box)
        for label, box in zip(self.size_labels, self.size):
            form.addRow(label, box)
        self.list = QtWidgets.QListWidget()
        self.add_button = QtWidgets.QPushButton("Add obstacle")
        self.add_button.clicked.connect(self.add)
        self.remove_button = QtWidgets.QPushButton("Remove selected")
        self.remove_button.clicked.connect(self.remove_selected)
        self.clear_button = QtWidgets.QPushButton("Remove all")
        self.clear_button.clicked.connect(self.clear)
        self.status_label = QtWidgets.QLabel("")
        self.status_label.setWordWrap(True)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.remove_button)
        row.addWidget(self.clear_button)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.add_button)
        layout.addWidget(self.list, 1)
        layout.addLayout(row)
        layout.addWidget(self.status_label)
        self._on_kind(self.kind.currentText())
        self._refresh()

    @staticmethod
    def _spin(lo, hi, value):
        box = QtWidgets.QDoubleSpinBox()
        box.setRange(lo, hi)
        box.setDecimals(1)
        box.setSingleStep(10)
        box.setSuffix(" mm")
        box.setValue(value)
        return box

    def _on_kind(self, kind: str) -> None:
        names = DIM_NAMES[kind]
        for i in range(3):
            show = i < len(names)
            self.size_labels[i].setVisible(show)
            self.size[i].setVisible(show)
            if show:
                self.size_labels[i].setText(names[i].capitalize() + ":")

    def set_robot(self, model) -> None:
        self.model = model
        self._refresh()

    # ---- editing -------------------------------------------------------------
    def add(self) -> bool:
        kind = self.kind.currentText()
        n = len(DIM_NAMES[kind])
        name = unique_name([o.name for o in self.obstacles], self.name_edit.text().strip() or kind)
        try:
            ob = Obstacle(name, kind, tuple(b.value() / 1000 for b in self.pos),
                          tuple(b.value() / 1000 for b in self.size[:n]))
        except SceneError as err:
            self.status_label.setText(str(err))
            return False
        self.obstacles.append(ob)
        self.name_edit.clear()
        self._refresh()
        return True

    def remove_selected(self) -> None:
        row = self.list.currentRow()
        if 0 <= row < len(self.obstacles):
            del self.obstacles[row]
            self._refresh()

    def clear(self) -> None:
        self.obstacles = []
        self._refresh()

    def set_obstacles(self, obstacles: list) -> None:
        self.obstacles = list(obstacles)
        self._refresh()

    def _refresh(self) -> None:
        self.list.clear()
        for o in self.obstacles:
            p = ", ".join(f"{v * 1000:.0f}" for v in o.position)
            s = " x ".join(f"{v * 1000:.0f}" for v in o.size)
            self.list.addItem(f"{o.name}: {o.kind} at ({p}) mm, size {s} mm")
        self.obstaclesChanged.emit(list(self.obstacles))
        self.resync()

    def resync(self) -> None:
        """Push the obstacles to MoveIt when it is the chosen backend and connected; say what happened."""
        if not self.obstacles and self._get_backend_name() != "MoveIt":
            self.status_label.setText("No obstacles.")
            return
        if self._get_backend_name() != "MoveIt":
            self.status_label.setText("Drawn only. The Local backend does not avoid obstacles: choose Backend > MoveIt "
                                      "so the planner keeps clear of them.")
            return
        message = self._sync(list(self.obstacles))
        self.status_label.setText(message)
