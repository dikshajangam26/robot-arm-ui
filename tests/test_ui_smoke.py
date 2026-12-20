import pytest
import trimesh

pytest.importorskip("PySide6")
from PySide6 import QtWidgets  # noqa: E402

from ui.main_window import MainWindow  # noqa: E402
from ui.viewport import VIEWS  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_open_switch_views_and_remove(app, tmp_path):
    stl = tmp_path / "box.stl"
    trimesh.creation.box(extents=(200, 100, 80)).export(stl)
    win = MainWindow()
    win.show()
    assert win.load_mesh_file(str(stl), "mm")
    assert "box" in win.reports
    for name in VIEWS:
        win.viewport.set_view(name)
    win.viewport.set_grid_visible(False)
    win.viewport.set_axes_visible(False)
    win.remove_object("box")
    assert not win.reports
    win.close()


def test_open_robot_shows_tree_and_details(app, tmp_path):
    from tests.test_robot_loader import TWO_LINK
    urdf = tmp_path / "r.urdf"
    urdf.write_text(TWO_LINK)
    win = MainWindow()
    win.show()
    assert win.load_robot_file(str(urdf))
    assert win.robot_item.text(0) == "Robot: two_link"
    assert win.robot_item.childCount() == 3          # movable joints, other joints, links
    assert "1 can move" in win.props.toPlainText()
    win.close_robot()
    assert win.robot is None and win.robot_item.childCount() == 0
    win.close()


def test_bad_robot_file_does_not_crash(app, tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", staticmethod(lambda *a, **k: shown.append(a[2])))
    win = MainWindow()
    assert not win.load_robot_file(str(tmp_path / "missing.urdf"))
    assert shown and "not found" in shown[0]
    win.close()
