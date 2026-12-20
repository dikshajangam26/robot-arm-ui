import pytest
import trimesh

from core.model.mesh_io import MeshLoadError, load_mesh


def make_box_stl(tmp_path, extents):
    path = tmp_path / "box.stl"
    trimesh.creation.box(extents=extents).export(path)
    return str(path)


def test_mm_file_becomes_metres(tmp_path):
    mesh, report = load_mesh(make_box_stl(tmp_path, (200, 100, 80)), "mm")
    assert report.size_m == pytest.approx((0.2, 0.1, 0.08), abs=1e-6)
    assert report.watertight
    assert report.suggest_units is None
    assert report.triangles == 12


def test_metre_file_read_as_mm_suggests_metres(tmp_path):
    _, report = load_mesh(make_box_stl(tmp_path, (0.2, 0.1, 0.08)), "mm")
    assert report.suggest_units == "m"


def test_mm_file_read_as_metres_suggests_mm(tmp_path):
    _, report = load_mesh(make_box_stl(tmp_path, (200, 100, 80)), "m")
    assert report.suggest_units == "mm"


def test_missing_file_gives_friendly_error(tmp_path):
    with pytest.raises(MeshLoadError, match="not found"):
        load_mesh(str(tmp_path / "nope.stl"), "mm")


def test_wrong_file_type_gives_friendly_error(tmp_path):
    bad = tmp_path / "notes.txt"
    bad.write_text("hello")
    with pytest.raises(MeshLoadError, match="not an STL or OBJ"):
        load_mesh(str(bad), "mm")


def test_empty_stl_gives_friendly_error(tmp_path):
    empty = tmp_path / "empty.stl"
    empty.write_bytes(b"")
    with pytest.raises(MeshLoadError):
        load_mesh(str(empty), "mm")


def test_mesh_with_a_hole_is_flagged(tmp_path):
    box = trimesh.creation.box(extents=(100, 100, 100))
    box.faces = box.faces[:-2]  # remove two triangles = a hole
    path = tmp_path / "holey.stl"
    box.export(path)
    _, report = load_mesh(str(path), "mm")
    assert not report.watertight
    assert any("holes" in w for w in report.warnings)
