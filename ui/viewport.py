"""The 3D view: Z up, metres, floor grid, origin axes and camera presets."""
from __future__ import annotations

import math

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtWidgets
from pyvistaqt import QtInteractor

# name: (direction the camera sits in, up vector). Z is up, like ROS.
VIEWS = {
    "Isometric": ((1.0, -1.0, 0.8), (0, 0, 1)),
    "Front": ((0, -1, 0), (0, 0, 1)),
    "Back": ((0, 1, 0), (0, 0, 1)),
    "Left": ((-1, 0, 0), (0, 0, 1)),
    "Right": ((1, 0, 0), (0, 0, 1)),
    "Top": ((0, 0, 1), (0, 1, 0)),
}
AXIS_LENGTH_M = 0.3
TOOL_AXIS_LENGTH_M = 0.08
TARGET_RADIUS_M = 0.02


def polydata_from_trimesh(mesh) -> pv.PolyData:
    return pv.PolyData.from_regular_faces(np.asarray(mesh.vertices), np.asarray(mesh.faces))


class Viewport(QtWidgets.QWidget):
    pointPicked = QtCore.Signal(float, float, float)    # a click in pick mode: x, y, z in metres

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.plotter = QtInteractor(self)
        layout.addWidget(self.plotter)
        self.plotter.set_background("#2b2f36", top="#4a5160")
        self.plotter.add_axes(line_width=2)  # small gizmo in the corner
        self.plotter.interactor.installEventFilter(self)   # sees clicks for pick mode; never blocks them

        self._objects: dict[str, pv.PolyData] = {}
        self._robot_actors: list[tuple[str, object]] = []  # (link name, actor)
        self._robot_bounds = None
        self._tool_actors: list = []
        self._target_actor = None
        self._obstacle_names: list[str] = []
        self._pick_mode = False
        self._press_pos = None
        self._view = "Isometric"
        self._grid_on = True
        self._axes_on = True
        self._half = 0.0
        self._grid_actor = None
        self._axis_actors = []
        self._build_floor(2.0)
        self._build_axes()
        self.set_view("Isometric")

    # ---- floor and axes -------------------------------------------------
    def _build_floor(self, half: float) -> None:
        self._half = half
        step = 0.1 if half <= 2 else 0.5
        n = int(round(2 * half / step))
        plane = pv.Plane(center=(0, 0, 0), direction=(0, 0, 1), i_size=2 * half,
                         j_size=2 * half, i_resolution=n, j_resolution=n)
        self._grid_actor = self.plotter.add_mesh(
            plane, style="wireframe", color="#8b93a3", opacity=0.45, line_width=1,
            lighting=False, name="floor_grid", pickable=False, reset_camera=False)
        self._grid_actor.visibility = self._grid_on

    def _build_axes(self) -> None:
        for name, end, color in (("axis_x", (AXIS_LENGTH_M, 0, 0), "#e5484d"),
                                 ("axis_y", (0, AXIS_LENGTH_M, 0), "#3fb950"),
                                 ("axis_z", (0, 0, AXIS_LENGTH_M), "#4c8dff")):
            actor = self.plotter.add_mesh(pv.Line((0, 0, 0), end), color=color, line_width=4,
                                          name=name, pickable=False, reset_camera=False)
            actor.visibility = self._axes_on
            self._axis_actors.append(actor)

    def set_grid_visible(self, on: bool) -> None:
        self._grid_on = on
        self._grid_actor.visibility = on
        self.plotter.render()

    def set_axes_visible(self, on: bool) -> None:
        self._axes_on = on
        for actor in self._axis_actors:
            actor.visibility = on
        self.plotter.render()

    # ---- objects --------------------------------------------------------
    def add_object(self, name: str, poly: pv.PolyData, color: str) -> None:
        self._objects[name] = poly
        self.plotter.add_mesh(poly, name=name, color=color, smooth_shading=False,
                              show_edges=False, reset_camera=False)
        b = poly.bounds
        needed = math.ceil(max(abs(b[0]), abs(b[1]), abs(b[2]), abs(b[3])) + 0.5)
        if needed > self._half:
            self._build_floor(float(needed))
        self.set_view(self._view)

    def remove_object(self, name: str) -> None:
        if name in self._objects:
            self.plotter.remove_actor(name)
            del self._objects[name]
            self.plotter.render()

    # ---- robot ----------------------------------------------------------
    def set_robot(self, pieces, link_transforms: dict, bounds) -> None:
        """pieces: list of (link name, trimesh mesh in link frame, colour). Draws at the given pose."""
        self.clear_robot()
        for i, (link, mesh, color) in enumerate(pieces):
            actor = self.plotter.add_mesh(polydata_from_trimesh(mesh), name=f"robot_{i}", color=color,
                                          smooth_shading=True, pickable=False, reset_camera=False)
            self._robot_actors.append((link, actor))
        self._robot_bounds = bounds
        self.update_robot_pose(link_transforms)
        needed = math.ceil(max(abs(v) for v in bounds[:2] + bounds[3:5]) + 0.5) if bounds else 0
        if needed > self._half:
            self._build_floor(float(needed))
        self.set_view(self._view)

    def update_robot_pose(self, link_transforms: dict) -> None:
        for link, actor in self._robot_actors:
            actor.user_matrix = np.asarray(link_transforms[link], dtype=float)
        self.plotter.render()

    def set_tool_frame(self, matrix) -> None:
        """Show a small red/green/blue marker at the given 4x4 pose, or hide it with None."""
        if not self._tool_actors:
            for name, end, color in (("tool_x", (TOOL_AXIS_LENGTH_M, 0, 0), "#ff5555"),
                                     ("tool_y", (0, TOOL_AXIS_LENGTH_M, 0), "#55dd66"),
                                     ("tool_z", (0, 0, TOOL_AXIS_LENGTH_M), "#5599ff")):
                self._tool_actors.append(self.plotter.add_mesh(
                    pv.Line((0, 0, 0), end), color=color, line_width=5, name=name,
                    pickable=False, reset_camera=False, lighting=False))
        for actor in self._tool_actors:
            actor.visibility = matrix is not None
            if matrix is not None:
                actor.user_matrix = np.asarray(matrix, dtype=float)
        self.plotter.render()

    def set_target_marker(self, point) -> None:
        """Show an orange ball at (x, y, z) metres, or hide it with None. Marks where 'Go to point' is sending the tool."""
        if self._target_actor is not None:
            self.plotter.remove_actor("target_marker")
            self._target_actor = None
        if point is not None:
            ball = pv.Sphere(radius=TARGET_RADIUS_M, center=tuple(float(v) for v in point))
            self._target_actor = self.plotter.add_mesh(ball, color="#ff8c1a", name="target_marker", pickable=False,
                                                       reset_camera=False)
        self.plotter.render()

    def clear_robot(self) -> None:
        for i in range(len(self._robot_actors)):
            self.plotter.remove_actor(f"robot_{i}")
        self._robot_actors = []
        self._robot_bounds = None

    def scene_bounds(self) -> tuple:
        boxes = [p.bounds for p in self._objects.values()]
        if self._robot_bounds:
            b = self._robot_bounds
            boxes.append((b[0], b[3], b[1], b[4], b[2], b[5]))
        if not boxes:
            return (-0.5, 0.5, -0.5, 0.5, 0.0, 0.6)
        arr = np.array(boxes)
        return (arr[:, 0].min(), arr[:, 1].max(), arr[:, 2].min(), arr[:, 3].max(),
                arr[:, 4].min(), arr[:, 5].max())

    # ---- camera ---------------------------------------------------------
    def set_view(self, name: str) -> None:
        self._view = name
        direction, up = VIEWS[name]
        d = np.array(direction, float)
        d /= np.linalg.norm(d)
        b = self.scene_bounds()
        center = np.array([(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2])
        diag = float(np.linalg.norm([b[1] - b[0], b[3] - b[2], b[5] - b[4]]))
        dist = max(1.5, 2.2 * diag)
        self.plotter.camera_position = [tuple(center + d * dist), tuple(center), up]
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    def close(self) -> bool:
        self.plotter.close()
        return super().close()


    # ---- clicking a point (Go to point) -----------------------------------------
    def set_pick_mode(self, on: bool) -> None:
        """While on, a short left click (not a drag) in the 3D view emits pointPicked with the spot clicked."""
        self._pick_mode = bool(on)
        self.plotter.interactor.setCursor(QtCore.Qt.CursorShape.CrossCursor if on else QtCore.Qt.CursorShape.ArrowCursor)

    def pick_world_point(self, x: float, y: float):
        """The world point under pixel (x, y) (y from the top). It is on the first object hit, else on the floor
        (z = 0). None when the click is above the horizon."""
        import vtk
        from core.pick import ray_hits_plane
        renderer = self.plotter.renderer
        height = self.plotter.interactor.height()
        dpr = self.plotter.interactor.devicePixelRatioF()
        vx, vy = x * dpr, (height - y) * dpr
        picker = vtk.vtkCellPicker()
        picker.SetTolerance(0.001)
        if picker.Pick(vx, vy, 0, renderer) and picker.GetCellId() >= 0:
            return tuple(float(v) for v in picker.GetPickPosition())
        def world(z):
            renderer.SetDisplayPoint(vx, vy, z)
            renderer.DisplayToWorld()
            w = renderer.GetWorldPoint()
            return np.array(w[:3]) / (w[3] if w[3] else 1.0)
        hit = ray_hits_plane(world(0.0), world(1.0), 0.0)
        return None if hit is None else tuple(float(v) for v in hit)

    def eventFilter(self, obj, event):
        if self._pick_mode and obj is self.plotter.interactor:
            kind = event.type()
            if kind == QtCore.QEvent.Type.MouseButtonPress and event.button() == QtCore.Qt.MouseButton.LeftButton:
                self._press_pos = event.position()
            elif kind == QtCore.QEvent.Type.MouseButtonRelease and event.button() == QtCore.Qt.MouseButton.LeftButton \
                    and self._press_pos is not None:
                moved = (event.position() - self._press_pos).manhattanLength()
                self._press_pos = None
                if moved < 5:
                    point = self.pick_world_point(event.position().x(), event.position().y())
                    if point is not None:
                        self.pointPicked.emit(*point)
        return False            # never swallow the event: rotating the camera keeps working

    # ---- obstacles (Step 15) and path (Step 13) --------------------------------------
    def set_obstacles(self, obstacles) -> None:
        for name in self._obstacle_names:
            self.plotter.remove_actor(name)
        self._obstacle_names = []
        for ob in obstacles:
            if ob.kind == "box":
                mesh = pv.Cube(center=ob.position, x_length=ob.size[0], y_length=ob.size[1], z_length=ob.size[2])
            elif ob.kind == "sphere":
                mesh = pv.Sphere(radius=ob.size[0], center=ob.position)
            else:
                mesh = pv.Cylinder(center=ob.position, direction=(0, 0, 1), radius=ob.size[0], height=ob.size[1])
            name = f"obstacle_{ob.name}"
            self.plotter.add_mesh(mesh, name=name, color="#d9534f", opacity=0.55, reset_camera=False)
            self._obstacle_names.append(name)
        self.plotter.render()

    def set_path_line(self, points) -> None:
        """Draw the tool's planned route as a blue line (list of (x, y, z)), or hide it with None."""
        self.plotter.remove_actor("path_line")
        if points is not None and len(points) >= 2:
            self.plotter.add_mesh(pv.lines_from_points(np.asarray(points, float)), name="path_line", color="#1d9bf0",
                                  line_width=3, pickable=False, reset_camera=False, lighting=False)
        self.plotter.render()

    def set_waypoint_markers(self, points) -> None:
        """Small green balls at the waypoints (list of (x, y, z)), or none with an empty list."""
        self.plotter.remove_actor("waypoint_markers")
        if points:
            balls = pv.PolyData()
            for p in points:
                balls = balls.merge(pv.Sphere(radius=0.015, center=tuple(float(v) for v in p)))
            self.plotter.add_mesh(balls, name="waypoint_markers", color="#2ecc71", pickable=False, reset_camera=False)
        self.plotter.render()
