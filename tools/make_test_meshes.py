"""Make a few test meshes (units: millimetres, like most CAD files) in ./test_meshes"""
from pathlib import Path

import trimesh

out = Path("test_meshes")
out.mkdir(exist_ok=True)

box = trimesh.creation.box(extents=(200, 100, 80))
box.export(out / "box_200x100x80_mm.stl")

cylinder = trimesh.creation.cylinder(radius=50, height=150, sections=48)
cylinder.export(out / "cylinder_r50_h150_mm.stl")

ball = trimesh.creation.icosphere(subdivisions=3, radius=70)
ball.export(out / "ball_r70_mm.stl")

# Same size as the box above but written in METRES: loading it as mm should trigger the unit check.
small = trimesh.creation.box(extents=(0.2, 0.1, 0.08))
small.export(out / "box_in_metres.stl")

print("Made 4 files in", out.resolve())
