"""Main window: menus, toolbar, scene tree, properties panel and the 3D view."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from core.backend import BackendError, LocalBackend, MoveItBackend
from core.model.mesh_io import SUPPORTED, MeshLoadError, MeshReport, load_mesh
from core.model.robot_loader import (ROBOT_SUFFIXES, RobotLoadError, RobotModel, load_robot,
                                     parse_xacro_args)
from ui.joint_panel import JointPanel
from ui.goto_panel import GotoPanel
from ui.plan_panel import PlanPanel
from ui.waypoint_panel import WaypointPanel
from ui.run_panel import RunPanel
from ui.obstacle_panel import ObstaclePanel
from core.project import Project, ProjectError, SUFFIX, load_project, save_project
from core.ros.trajectory_executor import RclpyTrajectoryExecutor
from ui.teleop_panel import TeleopPanel
from core.moveit.config_package import best_group, parse_srdf
from core.ros.joint_state_link import LinkError
from core.ros.moveit_services import RclpyMoveItServices
from ui.moveit_panel import CRASHED, READY, STOPPED, STOPPING, MoveItPanel
from ui.ros_link import RosLinkController
from ui.viewport import VIEWS, Viewport, polydata_from_trimesh

COLORS = ["#4c9be8", "#e8a24c", "#6fcf97", "#bb6bd9", "#eb5757"]
NAME_ROLE = QtCore.Qt.ItemDataRole.UserRole          # object name / link name / joint name
KIND_ROLE = QtCore.Qt.ItemDataRole.UserRole + 1      # "object", "link" or "joint"
NO_ROBOT_TEXT = "Robot (not loaded yet)"
HINT_TEXT = "Select something in the Scene panel to see its details."
MAX_RECENT = 5
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MOVEIT_FOLDER = PROJECT_ROOT / "ros_ws" / "src"   # where the MoveIt Setup Assistant output goes


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, source_factory=None, services_factory=None, executor_factory=None):
        super().__init__()
        self._executor_factory = executor_factory or RclpyTrajectoryExecutor
        self.robot_path: str | None = None
        self.robot_args: dict = {}
        self.setWindowTitle("Robot Arm UI")
        self.resize(1280, 800)
        self.settings = QtCore.QSettings("Spaceborn", "RobotArmUI")
        self.reports: dict[str, MeshReport] = {}
        self.robot: RobotModel | None = None
        self.backends = {b.name: b for b in (LocalBackend(), MoveItBackend(services_factory or RclpyMoveItServices))}
        self.backend = self.backends["Local"]
        self._backend_poll = QtCore.QTimer(self)      # waits for MoveIt's kinematics services after it starts
        self._backend_poll.setInterval(500)
        self._backend_poll.timeout.connect(self._poll_moveit_backend)
        self._poll_tries = 0
        self.link = RosLinkController(*([source_factory] if source_factory else []), parent=self)
        self.link.jointsReceived.connect(self._on_link_joints)
        self.link.statusChanged.connect(self._on_link_status)

        self.viewport = Viewport(self)
        self.setCentralWidget(self.viewport)
        self._make_docks()
        self._make_actions()
        self._make_follow_action()
        self._make_menus_and_toolbar()
        self.statusBar().showMessage("Ready. Use File > Open robot... or File > Open mesh..., or drop a file here.")
        self.setAcceptDrops(True)
        geometry = self.settings.value("geometry")
        if geometry:
            self.restoreGeometry(geometry)

    # ---- building the window -------------------------------------------
    def _make_docks(self) -> None:
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabel("Scene")
        self.robot_item = QtWidgets.QTreeWidgetItem(self.tree, [NO_ROBOT_TEXT])
        self.robot_item.setForeground(0, QtGui.QBrush(QtGui.QColor("gray")))
        self.objects_item = QtWidgets.QTreeWidgetItem(self.tree, ["Objects"])
        self.objects_item.setExpanded(True)
        self.tree.itemSelectionChanged.connect(self._on_selection)
        scene_dock = QtWidgets.QDockWidget("Scene", self)
        scene_dock.setObjectName("sceneDock")
        scene_dock.setWidget(self.tree)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, scene_dock)

        self.props = QtWidgets.QPlainTextEdit()
        self.props.setReadOnly(True)
        self.props.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        self.props.setPlainText(HINT_TEXT)
        props_dock = QtWidgets.QDockWidget("Properties", self)
        props_dock.setObjectName("propsDock")
        props_dock.setWidget(self.props)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, props_dock)

        self.joint_panel = JointPanel()
        self.joint_panel.valuesChanged.connect(self._apply_pose)
        self.joint_panel.toolFrameChanged.connect(self._apply_pose)
        joints_dock = QtWidgets.QDockWidget("Joints and tool pose", self)
        joints_dock.setObjectName("jointsDock")
        joints_dock.setWidget(self.joint_panel)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, joints_dock)
        self.splitDockWidget(props_dock, joints_dock, QtCore.Qt.Orientation.Vertical)
        folders = [str(DEFAULT_MOVEIT_FOLDER)] + [f for f in self._json_setting("moveit_folders", []) if f != str(DEFAULT_MOVEIT_FOLDER)]
        self.teleop_panel = TeleopPanel(self.joint_panel.values, self.joint_panel.tool_link, lambda: self.backend)
        self.teleop_panel.jointsRequested.connect(self.joint_panel.set_values)
        self.teleop_panel.homeRequested.connect(self.joint_panel.reset)
        self.teleop_panel.selectedJointChanged.connect(self.joint_panel.highlight)
        teleop_dock = QtWidgets.QDockWidget("Keyboard teleop", self)
        teleop_dock.setObjectName("teleopDock")
        teleop_dock.setWidget(self.teleop_panel)
        self.teleop_dock = teleop_dock
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, teleop_dock)
        self.tabifyDockWidget(props_dock, teleop_dock)
        self.plan_panel = PlanPanel(self.joint_panel.values, lambda: self.backend)
        self.plan_panel.jointsRequested.connect(self.joint_panel.set_values)
        self.plan_panel.playingChanged.connect(self._on_preview_playing)
        plan_dock = QtWidgets.QDockWidget("Plan and preview", self)
        plan_dock.setObjectName("planDock")
        plan_dock.setWidget(self.plan_panel)
        self.plan_dock = plan_dock
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, plan_dock)
        self.tabifyDockWidget(props_dock, plan_dock)
        self.goto_panel = GotoPanel(self.joint_panel.values, self.joint_panel.tool_link, lambda: self.backend,
                                    self._current_tool_pose, self.plan_panel)
        self.goto_panel.targetChanged.connect(self.viewport.set_target_marker)
        goto_dock = QtWidgets.QDockWidget("Go to point", self)
        goto_dock.setObjectName("gotoDock")
        goto_dock.setWidget(self.goto_panel)
        self.goto_dock = goto_dock
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, goto_dock)
        self.tabifyDockWidget(props_dock, goto_dock)
        self.viewport.pointPicked.connect(self.goto_panel.on_picked)
        self.goto_panel.pickModeChanged.connect(self.viewport.set_pick_mode)
        self.waypoint_panel = WaypointPanel(self.joint_panel.values, self.joint_panel.tool_link, lambda: self.backend,
                                            self.plan_panel, self.goto_panel)
        self.waypoint_panel.waypointsChanged.connect(self.viewport.set_waypoint_markers)
        self.waypoint_panel.pathPlanned.connect(self.viewport.set_path_line)
        self.waypoint_dock = self._add_tab_dock("Waypoints", "waypointDock", self.waypoint_panel, props_dock)
        self.obstacle_panel = ObstaclePanel(lambda: self.backend.name, self._sync_obstacles)
        self.obstacle_panel.obstaclesChanged.connect(self.viewport.set_obstacles)
        self.obstacle_dock = self._add_tab_dock("Obstacles", "obstacleDock", self.obstacle_panel, props_dock)
        self.run_panel = RunPanel(lambda: self._executor_factory(), lambda: self.plan_panel.result, self.plan_panel)
        self.run_dock = self._add_tab_dock("Run on robot", "runDock", self.run_panel, props_dock)
        goto_dock.raise_()
        self.moveit_panel = MoveItPanel(folders, str(self.settings.value("moveit_package", "") or ""))
        self.moveit_panel.foldersChanged.connect(self._save_moveit_folders)
        self.moveit_panel.packageChanged.connect(lambda path: self.settings.setValue("moveit_package", path))
        self.moveit_panel.stateChanged.connect(self._on_moveit_state)
        self.moveit_dock = QtWidgets.QDockWidget("MoveIt", self)
        self.moveit_dock.setObjectName("moveitDock")
        self.moveit_dock.setWidget(self.moveit_panel)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, self.moveit_dock)
        self.resizeDocks([self.moveit_dock], [250], QtCore.Qt.Orientation.Vertical)
        self.resizeDocks([scene_dock, props_dock], [280, 400], QtCore.Qt.Orientation.Horizontal)
        self.resizeDocks([props_dock, joints_dock], [300, 500], QtCore.Qt.Orientation.Vertical)

    def _add_tab_dock(self, title: str, name: str, widget, tab_with) -> QtWidgets.QDockWidget:
        dock = QtWidgets.QDockWidget(title, self)
        dock.setObjectName(name)
        dock.setWidget(widget)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self.tabifyDockWidget(tab_with, dock)
        return dock

    def _make_actions(self) -> None:
        def act(text, slot, shortcut=None, checkable=False, checked=False):
            a = QtGui.QAction(text, self)
            a.setCheckable(checkable)
            if checkable:
                a.setChecked(checked)
                a.toggled.connect(slot)
            else:
                a.triggered.connect(lambda _=False: slot())
            if shortcut:
                a.setShortcut(shortcut)
            return a

        self.open_robot_act = act("Open robot...", self.open_robot_dialog, "Ctrl+R")
        self.close_robot_act = act("Close robot", self.close_robot)
        self.add_pkg_act = act("Add package folder...", self.add_package_folder)
        self.add_moveit_folder_act = act("Add MoveIt config folder...", lambda: self.moveit_panel.add_folder_dialog())
        self.open_act = act("Open mesh...", self.open_dialog, "Ctrl+O")
        self.remove_act = act("Remove selected object", self.remove_selected, "Delete")
        self.clear_act = act("Clear all objects", self.clear_objects)
        self.save_project_act = act("Save project...", self.save_project_dialog, "Ctrl+S")
        self.open_project_act = act("Open project...", self.open_project_dialog, "Ctrl+Shift+O")
        self.quit_act = act("Quit", self.close, "Ctrl+Q")
        self.grid_act = act("Floor grid", self.viewport.set_grid_visible, checkable=True, checked=True)
        self.axes_act = act("Origin axes", self.viewport.set_axes_visible, checkable=True, checked=True)
        self.view_acts = []
        for i, name in enumerate(VIEWS, start=1):
            a = QtGui.QAction(name, self)
            a.setShortcut(f"Ctrl+{i}")
            a.triggered.connect(lambda _=False, n=name: self.viewport.set_view(n))
            self.view_acts.append(a)

    def _make_follow_action(self) -> None:
        self.follow_act = QtGui.QAction("Follow robot (/joint_states)", self)
        self.follow_act.setCheckable(True)
        self.follow_act.setToolTip("Make the 3D arm copy the joint angles of the running MoveIt / robot. "
                                   "The sliders then only show the angles.")
        self.follow_act.toggled.connect(self._on_follow_toggled)

    def _make_menus_and_toolbar(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        file_menu.addAction(self.open_robot_act)
        self.recent_menu = file_menu.addMenu("Recent robots")
        file_menu.addActions([self.add_pkg_act, self.close_robot_act])
        file_menu.addAction(self.add_moveit_folder_act)
        file_menu.addSeparator()
        file_menu.addActions([self.open_act, self.remove_act, self.clear_act])
        file_menu.addSeparator()
        file_menu.addActions([self.save_project_act, self.open_project_act])
        file_menu.addSeparator()
        file_menu.addAction(self.quit_act)
        view_menu = self.menuBar().addMenu("&View")
        view_menu.addActions(self.view_acts)
        view_menu.addSeparator()
        view_menu.addActions([self.grid_act, self.axes_act])
        view_menu.addSeparator()
        view_menu.addAction(self.moveit_dock.toggleViewAction())
        view_menu.addAction(self.teleop_dock.toggleViewAction())
        for dock in (self.waypoint_dock, self.obstacle_dock, self.run_dock):
            view_menu.addAction(dock.toggleViewAction())
        robot_menu = self.menuBar().addMenu("&Robot")
        robot_menu.addAction(self.follow_act)
        self._refresh_recent_menu()

        bar = self.addToolBar("Main")
        bar.setObjectName("mainBar")
        bar.addAction(self.open_robot_act)
        bar.addAction(self.open_act)
        bar.addWidget(QtWidgets.QLabel("  Mesh units: "))
        self.units = QtWidgets.QComboBox()
        self.units.addItems(["mm", "m"])
        self.units.setToolTip("The unit the numbers inside an STL/OBJ object file are in (robot files are always metres)")
        bar.addWidget(self.units)
        bar.addSeparator()
        bar.addActions(self.view_acts)
        bar.addSeparator()
        bar.addAction(self.follow_act)
        bar.addSeparator()
        bar.addWidget(QtWidgets.QLabel(" Backend: "))
        self.backend_combo = QtWidgets.QComboBox()
        for i, backend in enumerate(self.backends.values()):
            self.backend_combo.addItem(backend.name)
            self.backend_combo.setItemData(i, backend.status_text, QtCore.Qt.ItemDataRole.ToolTipRole)
            if not backend.available:
                self.backend_combo.model().item(i).setEnabled(False)  # greyed out until it can be used
        self.backend_combo.setCurrentText(self.backend.name)
        self.backend_combo.currentTextChanged.connect(self._on_backend_changed)
        bar.addWidget(self.backend_combo)
        self.backend_label = QtWidgets.QLabel(self.backend.status_text)
        self.statusBar().addPermanentWidget(self.backend_label)
        self.link_label = QtWidgets.QLabel("")
        self.statusBar().addPermanentWidget(self.link_label)

    # ---- settings helpers ----------------------------------------------
    def _json_setting(self, key: str, default):
        try:
            return json.loads(self.settings.value(key, "") or "null") or default
        except (ValueError, TypeError):
            return default

    def _last_dir(self) -> str:
        return str(self.settings.value("last_dir", str(Path.home())))

    # ---- robot ------------------------------------------------------------
    def open_robot_dialog(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open robot", self._last_dir(), "Robot files (*.urdf *.xacro *.xml);;All files (*)")
        if not path:
            return
        args = {}
        if Path(path).suffix.lower() == ".xacro":
            text, ok = QtWidgets.QInputDialog.getText(
                self, "Xacro arguments",
                "Arguments for this Xacro file, as name:=value separated by spaces.\n"
                "Example for the UR5e:  name:=ur ur_type:=ur5e\n"
                "Leave empty if the file needs none.",
                text=str(self.settings.value("xacro_args", "")))
            if not ok:
                return
            self.settings.setValue("xacro_args", text)
            try:
                args = parse_xacro_args(text)
            except RobotLoadError as err:
                QtWidgets.QMessageBox.warning(self, "Cannot open robot", str(err))
                return
        self.load_robot_file(path, args)

    def load_robot_file(self, path: str, args: dict | None = None) -> bool:
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            model = load_robot(path, args, self._json_setting("package_dirs", []))
        except RobotLoadError as err:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.warning(self, "Cannot open robot", str(err))
            self.statusBar().showMessage(f"Could not open {Path(path).name}")
            return False
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

        self.stop_following()
        self.robot = model
        self.robot_path, self.robot_args = str(path), dict(args or {})
        for backend in self.backends.values():
            backend.set_robot(model)
        self._update_moveit_group()
        self.viewport.set_robot([(p.link, p.mesh, p.color) for p in model.pieces],
                                model.link_transforms(), model.bounds_m)
        self._fill_robot_tree(model)
        self.joint_panel.set_robot(model)
        self.teleop_panel.set_robot(model)
        self.plan_panel.set_robot(model)
        self.goto_panel.set_robot(model)
        self.waypoint_panel.set_robot(model)
        self.obstacle_panel.set_robot(model)
        self.run_panel.set_robot(model)
        self.moveit_panel.set_robot(model)
        self._apply_pose()
        self.setWindowTitle(f"Robot Arm UI - {model.name}")
        self.tree.setCurrentItem(self.robot_item)
        self._on_selection()
        self.settings.setValue("last_dir", str(Path(path).parent))
        self._remember_recent(path, args or {})
        errors = sum(i.level == "error" for i in model.issues)
        warns = sum(i.level == "warning" for i in model.issues)
        self.statusBar().showMessage(
            f"Loaded robot '{model.name}': {len(model.links)} links, {len(model.movable_joints)} movable joints, "
            f"{errors} error(s), {warns} warning(s)")
        return True

    def _sync_obstacles(self, obstacles: list) -> str:
        """Send the obstacles to MoveIt's planning scene. Returns the sentence the Obstacles tab shows."""
        try:
            count = self.moveit_backend.sync_scene(obstacles)
        except BackendError as err:
            return f"MoveIt did not take the obstacles: {err}"
        return f"MoveIt's planning scene holds {count} obstacle(s); the planner keeps clear of them."

    # ---- project files (waypoints, obstacles, target point, options) ----------------
    def save_project_to(self, path: str) -> bool:
        point = self.goto_panel.point_m() if self.robot is not None else None
        project = Project(self.robot_path, self.robot_args, list(self.waypoint_panel.waypoints),
                          list(self.obstacle_panel.obstacles), tuple(point) if point is not None else None,
                          self.waypoint_panel.loop_box.isChecked(), self.waypoint_panel.straight_box.isChecked())
        try:
            save_project(path, project)
        except (ProjectError, OSError) as err:
            QtWidgets.QMessageBox.warning(self, "Cannot save project", str(err))
            return False
        self.statusBar().showMessage(f"Saved project {Path(path).name}", 8000)
        return True

    def open_project_from(self, path: str) -> bool:
        try:
            project = load_project(path)
        except (ProjectError, OSError) as err:
            QtWidgets.QMessageBox.warning(self, "Cannot open project", str(err))
            return False
        if project.robot_path and project.robot_path != self.robot_path:
            if not Path(project.robot_path).exists():
                QtWidgets.QMessageBox.warning(self, "Cannot open project",
                                              f"The robot file in this project is missing:\n{project.robot_path}")
                return False
            if not self.load_robot_file(project.robot_path, project.robot_args):
                return False
        self.waypoint_panel.set_waypoints(project.waypoints)
        self.waypoint_panel.loop_box.setChecked(project.loop)
        self.waypoint_panel.straight_box.setChecked(project.straight)
        self.obstacle_panel.set_obstacles(project.obstacles)
        if project.goto_point_m is not None and self.robot is not None:
            self.goto_panel.set_point_m(project.goto_point_m)
        self.statusBar().showMessage(
            f"Opened project {Path(path).name}: {len(project.waypoints)} waypoint(s), "
            f"{len(project.obstacles)} obstacle(s).", 8000)
        return True

    def save_project_dialog(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save project", self._last_dir(),
                                                        f"Robot Arm UI project (*{SUFFIX})")
        if path:
            if not path.endswith(SUFFIX):
                path += SUFFIX
            self.save_project_to(path)

    def open_project_dialog(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open project", self._last_dir(),
                                                        f"Robot Arm UI project (*{SUFFIX} *.json)")
        if path:
            self.open_project_from(path)

    def _current_tool_pose(self):
        """The 4x4 pose of the chosen tool link now, in the base frame (None with no robot)."""
        if self.robot is None:
            return None
        return self.backend.forward_kinematics(self.joint_panel.values(), self.joint_panel.tool_link())

    def _apply_pose(self) -> None:
        """Move the drawn robot to the slider values and update the tool readout."""
        if self.robot is None:
            return
        transforms = self.robot.link_transforms(self.joint_panel.values())
        self.viewport.update_robot_pose(transforms)
        tool = self.joint_panel.tool_link()
        if tool in transforms:
            try:
                pose = self.backend.forward_kinematics(self.joint_panel.values(), tool)
            except BackendError as err:
                self.statusBar().showMessage(str(err))
                return
            self.viewport.set_tool_frame(pose)
            self.joint_panel.show_pose(pose, self.robot.base_link)

    # ---- following the running robot (ROS link) ---------------------------
    def _set_follow_checked(self, on: bool) -> None:
        self.follow_act.blockSignals(True)
        self.follow_act.setChecked(on)
        self.follow_act.blockSignals(False)

    def _on_follow_toggled(self, on: bool) -> None:
        if not on:
            self.stop_following()
            return
        if self.robot is None:
            self._set_follow_checked(False)
            self.statusBar().showMessage("Open a robot first, then switch on Follow robot.", 8000)
            return
        try:
            self.link.start([j.name for j in self.robot.movable_joints])
        except LinkError as err:
            self._set_follow_checked(False)
            self.link_label.setText("ROS link: unavailable")
            self.statusBar().showMessage(str(err), 15000)
            return
        self.goto_panel.set_following(True)
        self.waypoint_panel.set_following(True)
        self.run_panel.set_following(True)
        self.plan_panel.set_following(True)      # first: it stops a running preview, which unlocks the sliders
        self.joint_panel.set_following(True)
        self.teleop_panel.set_following(True)

    def stop_following(self) -> None:
        self.link.stop()
        self.joint_panel.set_following(False)
        self.teleop_panel.set_following(False)
        self.goto_panel.set_following(False)
        self.waypoint_panel.set_following(False)
        self.run_panel.set_following(False)
        self.plan_panel.set_following(False)
        self._set_follow_checked(False)

    def _on_preview_playing(self, playing: bool) -> None:
        """While a planned motion plays, the sliders and the keys are locked so nothing fights the preview."""
        self.joint_panel.set_following(playing)
        self.teleop_panel.set_following(playing)

    def _on_link_joints(self, values: dict) -> None:
        self.joint_panel.set_values(values)

    def _on_link_status(self, state: str, text: str) -> None:
        self.link_label.setText(f"ROS link: {text}" if text else "")
        colour = {"live": "#2e9d4f", "stale": "#d9534f", "waiting": "#c79100"}.get(state, "")
        self.link_label.setStyleSheet(f"color: {colour};" if colour else "")

    def _on_moveit_state(self, state: str) -> None:
        """When MoveIt we started is ready, the arm starts following it (the person can switch it off)."""
        if state == READY and self.robot is not None and not self.follow_act.isChecked():
            self.follow_act.setChecked(True)
        if state == READY:
            self._connect_moveit_backend()
        elif state in (STOPPING, STOPPED, CRASHED):
            self._disconnect_moveit_backend()

    # ---- MoveIt kinematics (the MoveIt backend) ------------------------------------
    @property
    def moveit_backend(self) -> MoveItBackend:
        return self.backends["MoveIt"]

    def _connect_moveit_backend(self) -> None:
        """MoveIt is up: open our connection to it and wait until it answers the kinematics services."""
        try:
            self.moveit_backend.connect()
        except LinkError as err:
            self.statusBar().showMessage(str(err), 15000)
            return
        self._update_moveit_group()
        self._poll_tries = 0
        self._backend_poll.start()
        self._poll_moveit_backend()

    def _poll_moveit_backend(self) -> None:
        self._poll_tries += 1
        if self.moveit_backend.available:
            self._backend_poll.stop()
            self._refresh_backend_combo()
            self.statusBar().showMessage("MoveIt kinematics are ready: choose Backend > MoveIt to use them.", 10000)
            self.moveit_backend.forget_scene()          # a fresh MoveIt starts with an empty scene
            self.obstacle_panel.resync()
        elif self._poll_tries >= 40:            # about 20 seconds
            self._backend_poll.stop()
            self._refresh_backend_combo()
            self.statusBar().showMessage("MoveIt started, but its kinematics services (/compute_fk, /compute_ik) "
                                         "did not appear.", 15000)

    def _disconnect_moveit_backend(self) -> None:
        self._backend_poll.stop()
        if self.backend is self.moveit_backend:         # fall back to the one that always works
            self.backend = self.backends["Local"]
            self.backend_combo.blockSignals(True)
            self.backend_combo.setCurrentText(self.backend.name)
            self.backend_combo.blockSignals(False)
            self.backend_label.setText(self.backend.status_text)
            self.statusBar().showMessage("MoveIt stopped, so the app is using the Local backend again.", 8000)
            self._apply_pose()
        self.moveit_backend.disconnect()
        self._refresh_backend_combo()
        self.obstacle_panel.resync()

    def _update_moveit_group(self) -> None:
        """Tell the MoveIt backend which planning group moves the loaded robot (read from the config's .srdf)."""
        backend = self.moveit_backend
        if backend.services is None or self.robot is None:
            return
        backend.group = None
        package = self.moveit_panel.selected_package()
        try:
            if package is not None and package.srdf_files:
                backend.group = best_group(parse_srdf(package.srdf_files[0]), self.robot)
        except Exception:
            backend.group = None
        self._refresh_backend_combo()

    def _refresh_backend_combo(self) -> None:
        for i, backend in enumerate(self.backends.values()):
            self.backend_combo.model().item(i).setEnabled(backend.available)
            self.backend_combo.setItemData(i, backend.status_text, QtCore.Qt.ItemDataRole.ToolTipRole)
        self.backend_label.setText(self.backend.status_text)

    def _on_backend_changed(self, name: str) -> None:
        backend = self.backends.get(name)
        if backend is None or not backend.available:
            self.backend_combo.blockSignals(True)
            self.backend_combo.setCurrentText(self.backend.name)  # stay on the working one
            self.backend_combo.blockSignals(False)
            return
        self.backend = backend
        self.backend_label.setText(backend.status_text)
        self._apply_pose()
        self.waypoint_panel._emit_markers()
        self.obstacle_panel.resync()

    def _fill_robot_tree(self, model: RobotModel) -> None:
        self.robot_item.takeChildren()
        self.robot_item.setText(0, f"Robot: {model.name}")
        self.robot_item.setForeground(0, QtGui.QBrush(self.tree.palette().text().color()))

        def group(title: str, expanded: bool) -> QtWidgets.QTreeWidgetItem:
            g = QtWidgets.QTreeWidgetItem(self.robot_item, [title])
            g.setExpanded(expanded)
            return g

        def leaf(parent, text: str, name: str, kind: str) -> None:
            it = QtWidgets.QTreeWidgetItem(parent, [text])
            it.setData(0, NAME_ROLE, name)
            it.setData(0, KIND_ROLE, kind)

        movable = {j.name for j in model.movable_joints}
        moving = group(f"Movable joints ({len(movable)})", True)
        for joint in model.joints:
            if joint.name in movable:
                leaf(moving, joint.name, joint.name, "joint")
        fixed = group("Other joints", False)
        for joint in model.joints:
            if joint.name not in movable:
                leaf(fixed, f"{joint.name}  ({joint.type})", joint.name, "joint")
        links = group(f"Links ({len(model.links)})", False)
        for link in model.links:
            leaf(links, link, link, "link")
        self.robot_item.setExpanded(True)

    def close_robot(self) -> None:
        self.stop_following()
        self.robot = None
        for backend in self.backends.values():
            backend.set_robot(None)
        self.viewport.clear_robot()
        self.viewport.set_tool_frame(None)
        self.joint_panel.clear()
        self.teleop_panel.set_robot(None)
        self.plan_panel.set_robot(None)
        self.goto_panel.set_robot(None)
        self.waypoint_panel.set_robot(None)
        self.obstacle_panel.set_robot(None)
        self.run_panel.set_robot(None)
        self.robot_path, self.robot_args = None, {}
        self.moveit_panel.set_robot(None)
        self.viewport.set_view(self.viewport._view)
        self.robot_item.takeChildren()
        self.robot_item.setText(0, NO_ROBOT_TEXT)
        self.robot_item.setForeground(0, QtGui.QBrush(QtGui.QColor("gray")))
        self.setWindowTitle("Robot Arm UI")
        self._on_selection()

    def _save_moveit_folders(self, folders: list) -> None:
        extra = [f for f in folders if f != str(DEFAULT_MOVEIT_FOLDER)]
        self.settings.setValue("moveit_folders", json.dumps(extra))

    def add_package_folder(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose a folder that CONTAINS ROS packages (for example /opt/ros/jazzy/share)", self._last_dir())
        if folder:
            dirs = self._json_setting("package_dirs", [])
            if folder not in dirs:
                dirs.append(folder)
            self.settings.setValue("package_dirs", json.dumps(dirs))
            self.statusBar().showMessage(f"Package folder added: {folder}. Open the robot again.")

    def _remember_recent(self, path: str, args: dict) -> None:
        recent = [r for r in self._json_setting("recent_robots", []) if r.get("path") != path]
        recent.insert(0, {"path": path, "args": args})
        self.settings.setValue("recent_robots", json.dumps(recent[:MAX_RECENT]))
        self._refresh_recent_menu()

    def _refresh_recent_menu(self) -> None:
        self.recent_menu.clear()
        recent = self._json_setting("recent_robots", [])
        for entry in recent:
            label = Path(entry["path"]).name
            if entry.get("args"):
                label += "  (" + " ".join(f"{k}:={v}" for k, v in entry["args"].items()) + ")"
            a = self.recent_menu.addAction(label)
            a.triggered.connect(lambda _=False, e=entry: self.load_robot_file(e["path"], e.get("args")))
        self.recent_menu.setEnabled(bool(recent))

    # ---- meshes (objects) ---------------------------------------------------
    def open_dialog(self) -> None:
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Open mesh", self._last_dir(), "Meshes (*.stl *.STL *.obj *.OBJ);;All files (*)")
        for path in paths:
            self.load_mesh_file(path)

    def load_mesh_file(self, path: str, units: str | None = None) -> bool:
        units = units or self.units.currentText()
        try:
            mesh, report = load_mesh(path, units)
        except MeshLoadError as err:
            QtWidgets.QMessageBox.warning(self, "Cannot open mesh", str(err))
            self.statusBar().showMessage(f"Could not open {Path(path).name}")
            return False

        name = self._unique_name(report.name)
        report.name = name
        color = COLORS[len(self.reports) % len(COLORS)]
        self.viewport.add_object(name, polydata_from_trimesh(mesh), color)
        self.reports[name] = report
        item = QtWidgets.QTreeWidgetItem(self.objects_item, [name])
        item.setData(0, NAME_ROLE, name)
        item.setData(0, KIND_ROLE, "object")
        self.tree.setCurrentItem(item)
        self.settings.setValue("last_dir", str(Path(path).parent))
        size = report.size_m
        self.statusBar().showMessage(
            f"Loaded {name}: {report.triangles} triangles, "
            f"{size[0]:.4f} x {size[1]:.4f} x {size[2]:.4f} m")

        if report.suggest_units:
            other = report.suggest_units
            answer = QtWidgets.QMessageBox.question(
                self, "Check the units", f"{report.unit_message}\n\nLoad it again as {other}?")
            if answer == QtWidgets.QMessageBox.StandardButton.Yes:
                self.remove_object(name)
                self.units.setCurrentText(other)
                return self.load_mesh_file(path, other)
        return True

    def _unique_name(self, base: str) -> str:
        name, n = base, 2
        while name in self.reports:
            name, n = f"{base}_{n}", n + 1
        return name

    def remove_selected(self) -> None:
        item = self.tree.currentItem()
        if item is not None and item.parent() is self.objects_item:
            self.remove_object(item.data(0, NAME_ROLE))

    def remove_object(self, name: str) -> None:
        self.viewport.remove_object(name)
        self.reports.pop(name, None)
        for i in range(self.objects_item.childCount()):
            if self.objects_item.child(i).data(0, NAME_ROLE) == name:
                self.objects_item.takeChild(i)
                break
        self._on_selection()

    def clear_objects(self) -> None:
        for name in list(self.reports):
            self.remove_object(name)

    # ---- details panel ------------------------------------------------------
    def _on_selection(self) -> None:
        item = self.tree.currentItem()
        kind = item.data(0, KIND_ROLE) if item is not None else None
        name = item.data(0, NAME_ROLE) if item is not None else None
        text = HINT_TEXT
        if item is self.robot_item and self.robot is not None:
            text = self.robot.summary_text()
        elif kind == "object" and name in self.reports:
            text = self.reports[name].text()
        elif kind == "joint" and self.robot is not None:
            joint = next((j for j in self.robot.joints if j.name == name), None)
            text = joint.text() if joint else HINT_TEXT
        elif kind == "link" and self.robot is not None:
            n = sum(1 for p in self.robot.pieces if p.link == name)
            text = f"Link:      {name}\nShapes:    {n} drawn"
        self.props.setPlainText(text)

    # ---- drag and drop, closing ---------------------------------------------
    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            suffix = Path(path).suffix.lower()
            if suffix in SUPPORTED:
                self.load_mesh_file(path)
            elif suffix in ROBOT_SUFFIXES:
                if suffix == ".xacro":
                    self.open_robot_dialog_for(path)
                else:
                    self.load_robot_file(path)

    def open_robot_dialog_for(self, path: str) -> None:
        text, ok = QtWidgets.QInputDialog.getText(
            self, "Xacro arguments", "Arguments as name:=value (leave empty if none):",
            text=str(self.settings.value("xacro_args", "")))
        if ok:
            self.settings.setValue("xacro_args", text)
            try:
                self.load_robot_file(path, parse_xacro_args(text))
            except RobotLoadError as err:
                QtWidgets.QMessageBox.warning(self, "Cannot open robot", str(err))

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.settings.setValue("geometry", self.saveGeometry())
        self.link.stop()
        self.run_panel.disconnect_controller()
        self._backend_poll.stop()
        self.moveit_backend.disconnect()
        self.moveit_panel.shutdown()        # never leave RViz / move_group running behind a closed window
        self.viewport.close()
        super().closeEvent(event)
