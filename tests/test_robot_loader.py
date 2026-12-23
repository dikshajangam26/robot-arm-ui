import os
from pathlib import Path

import numpy as np
import pytest
import trimesh

from core.model.robot_loader import RobotLoadError, load_robot, parse_xacro_args

TWO_LINK = """<?xml version="1.0"?>
<robot name="two_link">
  <link name="base"><visual><geometry><box size="0.2 0.2 0.1"/></geometry></visual></link>
  <link name="arm"><visual><origin xyz="0.5 0 0"/><geometry><cylinder radius="0.05" length="1.0"/></geometry></visual></link>
  <joint name="j1" type="revolute">
    <parent link="base"/><child link="arm"/><origin xyz="1 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-1.5" upper="1.5" velocity="2" effort="10"/>
  </joint>
</robot>
"""


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return str(path)


def messages(model, level):
    return [i.text for i in model.issues if i.level == level]


def test_simple_urdf_loads_and_moves(tmp_path):
    model = load_robot(write(tmp_path, "r.urdf", TWO_LINK))
    assert model.name == "two_link"
    assert [j.name for j in model.movable_joints] == ["j1"]
    assert model.base_link == "base"
    assert model.tip_links == ["arm"]
    assert len(model.pieces) == 2
    # at zero the arm link sits 1 m along x; turning j1 by +90 degrees moves it to +y
    assert model.link_transforms()["arm"][:3, 3] == pytest.approx([1, 0, 0])
    turned = model.link_transforms({"j1": np.pi / 2})["arm"]
    assert turned[:3, 3] == pytest.approx([1, 0, 0])            # the joint is AT x=1, so its own origin stays there
    assert turned[:3, 0] == pytest.approx([0, 1, 0], abs=1e-9)  # but its x axis now points along +y
    assert any("expects 6" in w for w in messages(model, "warning"))


def test_summary_text_mentions_key_facts(tmp_path):
    text = load_robot(write(tmp_path, "r.urdf", TWO_LINK)).summary_text()
    for expected in ("two_link", "Base link:  base", "1 can move", "j1"):
        assert expected in text


def test_revolute_joint_without_limit_is_an_error(tmp_path):
    bad = TWO_LINK.replace('<limit lower="-1.5" upper="1.5" velocity="2" effort="10"/>', "")
    model = load_robot(write(tmp_path, "r.urdf", bad))
    assert any("no lower/upper limit" in e for e in messages(model, "error"))


def test_missing_mesh_is_a_warning_not_a_crash(tmp_path):
    text = TWO_LINK.replace('<box size="0.2 0.2 0.1"/>', '<mesh filename="meshes/nope.stl"/>')
    model = load_robot(write(tmp_path, "r.urdf", text))
    assert len(model.pieces) == 1  # only the cylinder
    assert any("not found" in w for w in messages(model, "warning"))


def test_relative_mesh_is_found_and_scale_is_applied(tmp_path):
    (tmp_path / "meshes").mkdir()
    trimesh.creation.box(extents=(1000, 1000, 1000)).export(tmp_path / "meshes" / "big.stl")
    text = TWO_LINK.replace('<box size="0.2 0.2 0.1"/>', '<mesh filename="meshes/big.stl" scale="0.001 0.001 0.001"/>')
    model = load_robot(write(tmp_path, "r.urdf", text))
    base = next(p for p in model.pieces if p.link == "base")
    assert base.mesh.extents == pytest.approx([1, 1, 1], abs=1e-6)


def test_package_path_missing_gives_helpful_error(tmp_path):
    text = TWO_LINK.replace('<box size="0.2 0.2 0.1"/>', '<mesh filename="package://no_such_pkg/meshes/a.stl"/>')
    with pytest.raises(RobotLoadError, match="no_such_pkg"):
        load_robot(write(tmp_path, "r.urdf", text))


def test_package_folder_can_be_added(tmp_path):
    pkg = tmp_path / "pkgs" / "mypkg"
    (pkg / "meshes").mkdir(parents=True)
    (pkg / "package.xml").write_text('<package format="3"><name>mypkg</name><version>1.0.0</version>'
                                     '<description>x</description><maintainer email="a@b.c">a</maintainer>'
                                     '<license>MIT</license></package>')
    trimesh.creation.box(extents=(0.3, 0.3, 0.3)).export(pkg / "meshes" / "a.stl")
    text = TWO_LINK.replace('<box size="0.2 0.2 0.1"/>', '<mesh filename="package://mypkg/meshes/a.stl"/>')
    path = write(tmp_path, "elsewhere.urdf", text)
    with pytest.raises(RobotLoadError):
        load_robot(path)
    model = load_robot(path, package_dirs=[str(tmp_path / "pkgs")])
    assert len(model.pieces) == 2


def test_xacro_arguments(tmp_path):
    xacro = TWO_LINK.replace("<robot name=\"two_link\">", '<robot name="x" xmlns:xacro="http://www.ros.org/wiki/xacro">'
                             '<xacro:arg name="arm_len" default="1.0"/><xacro:arg name="spare" default="a"/>')
    xacro = xacro.replace('length="1.0"', 'length="$(arg arm_len)"')
    path = write(tmp_path, "r.xacro", xacro)
    short = load_robot(path)
    long_ = load_robot(path, {"arm_len": "2.5"})
    arm = lambda m: next(p for p in m.pieces if p.link == "arm").mesh.extents.max()
    assert arm(short) == pytest.approx(1.0, abs=1e-6)
    assert arm(long_) == pytest.approx(2.5, abs=1e-6)
    assert long_.xacro_args == {"arm_len": "2.5"}  # defaults are not mixed into what we show


def test_malformed_xml_gives_friendly_error(tmp_path):
    with pytest.raises(RobotLoadError, match="Could not read|not a valid"):
        load_robot(write(tmp_path, "r.urdf", "<robot><link name='a'></robot"))


def test_missing_and_wrong_files(tmp_path):
    with pytest.raises(RobotLoadError, match="not found"):
        load_robot(str(tmp_path / "nope.urdf"))
    with pytest.raises(RobotLoadError, match="not a URDF"):
        load_robot(write(tmp_path, "notes.txt", "hello"))


def test_disconnected_links_are_an_error(tmp_path):
    text = TWO_LINK.replace("</robot>", '<link name="lonely"/></robot>')
    model = load_robot(write(tmp_path, "r.urdf", text))
    assert any("separate pieces" in e for e in messages(model, "error"))


def test_parse_xacro_args():
    assert parse_xacro_args("name:=ur ur_type:=ur5e") == {"name": "ur", "ur_type": "ur5e"}
    assert parse_xacro_args("") == {}
    with pytest.raises(RobotLoadError):
        parse_xacro_args("oops")


def find_ur_xacro():
    """The real UR5e files: found through ROS (apt: ros-jazzy-ur-description) or UR_DESCRIPTION_DIR."""
    folder = os.environ.get("UR_DESCRIPTION_DIR")
    if not folder:
        try:
            from ament_index_python.packages import get_package_share_directory
            folder = get_package_share_directory("ur_description")
        except Exception:
            return None
    xacro = Path(folder) / "urdf" / "ur.urdf.xacro"
    return str(xacro) if xacro.is_file() else None


@pytest.mark.skipif(find_ur_xacro() is None, reason="ur_description is not installed")
def test_real_ur5e():
    model = load_robot(find_ur_xacro(), parse_xacro_args("name:=ur ur_type:=ur5e"))
    assert len(model.movable_joints) == 6
    assert not messages(model, "error") and not messages(model, "warning")
    assert len(model.pieces) >= 6
    # UR5e at zero pose: tool0 is 0.8172 m out, 0.2329 m sideways, 0.0628 m up (from the manufacturer's numbers)
    assert model.link_transforms()["tool0"][:3, 3] == pytest.approx([0.8172, 0.2329, 0.0628], abs=1e-3)


@pytest.mark.skipif(find_ur_xacro() is None, reason="ur_description is not installed")
def test_ur5e_kinematics_match_the_manufacturers_dh_numbers():
    """200 random poses: the robot file's kinematics must agree with Universal Robots' published DH table."""
    d = [0.1625, 0, 0, 0.1333, 0.0997, 0.0996]
    a = [0, -0.425, -0.3922, 0, 0, 0]
    alpha = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]

    def dh(theta, d_, a_, al_):
        ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(al_), np.sin(al_)
        return np.array([[ct, -st * ca, st * sa, a_ * ct], [st, ct * ca, -ct * sa, a_ * st],
                         [0, sa, ca, d_], [0, 0, 0, 1.0]])

    model = load_robot(find_ur_xacro(), parse_xacro_args("name:=ur ur_type:=ur5e"))
    names = [j.name for j in model.movable_joints]
    turn_z_180 = np.diag([-1, -1, 1, 1.0])  # the URDF base_link is UR's "base" frame turned 180 degrees about z
    rng = np.random.default_rng(7)
    for _ in range(200):
        q = rng.uniform(-np.pi, np.pi, 6)
        expected = np.eye(4)
        for i in range(6):
            expected = expected @ dh(q[i], d[i], a[i], alpha[i])
        got = model.link_transforms(dict(zip(names, q)))["tool0"]
        assert got == pytest.approx(turn_z_180 @ expected, abs=1e-6)


def test_xacro_with_a_relative_include_loads_from_any_folder(tmp_path, monkeypatch):
    """Setup-Assistant style files say  <xacro:include filename="other.urdf"/>  with no folder."""
    robot = tmp_path / "robot"
    robot.mkdir()
    (robot / "body.urdf").write_text(TWO_LINK)
    main = robot / "main.urdf.xacro"
    main.write_text('<?xml version="1.0"?><robot xmlns:xacro="http://www.ros.org/wiki/xacro" name="two_link">'
                    '<xacro:include filename="body.urdf"/></robot>')
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)                      # the app was started from some other folder
    model = load_robot(str(main))
    assert [j.name for j in model.movable_joints] == ["j1"]
    assert Path.cwd() == elsewhere                    # and we left the folder as we found it
