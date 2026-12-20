"""Load STL/OBJ meshes, convert them to metres and report problems in plain words."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import trimesh

UNIT_SCALE = {"mm": 0.001, "m": 1.0}
SUPPORTED = (".stl", ".obj")
TOO_BIG_M = 5.0      # an object bigger than this is probably the wrong unit
TOO_SMALL_M = 0.005  # an object smaller than this is probably the wrong unit


class MeshLoadError(Exception):
    """Raised with a message that is safe to show to the user."""


@dataclass
class MeshReport:
    name: str
    path: str
    units: str
    triangles: int
    bounds_m: tuple  # (xmin, ymin, zmin, xmax, ymax, zmax) in metres
    watertight: bool
    suggest_units: str | None = None
    unit_message: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def size_m(self) -> tuple:
        b = self.bounds_m
        return (b[3] - b[0], b[4] - b[1], b[5] - b[2])

    def text(self) -> str:
        b, s = self.bounds_m, self.size_m
        lines = [
            f"File:      {Path(self.path).name}",
            f"Units:     {self.units} (file) -> m",
            f"Triangles: {self.triangles}",
            f"Size (m):  {s[0]:.4f} x {s[1]:.4f} x {s[2]:.4f}",
            f"Min (m):   {b[0]:.4f}, {b[1]:.4f}, {b[2]:.4f}",
            f"Max (m):   {b[3]:.4f}, {b[4]:.4f}, {b[5]:.4f}",
            f"Closed:    {'yes' if self.watertight else 'NO - it has holes'}",
        ]
        notes = ([self.unit_message] if self.unit_message else []) + self.warnings
        if notes:
            lines += ["", "Notes:"] + [f"- {n}" for n in notes]
        return "\n".join(lines)


def load_mesh(path: str, units: str = "mm") -> tuple[trimesh.Trimesh, MeshReport]:
    """Read a mesh file and return it in metres, plus a report about it."""
    if units not in UNIT_SCALE:
        raise MeshLoadError(f"Unknown units '{units}'. Use mm or m.")
    p = Path(path)
    if not p.is_file():
        raise MeshLoadError(f"The file was not found:\n{p}")
    if p.suffix.lower() not in SUPPORTED:
        raise MeshLoadError(f"{p.name} is not an STL or OBJ file.")
    try:
        mesh = trimesh.load(p, force="mesh")
    except Exception as err:  # trimesh raises many kinds of errors
        raise MeshLoadError(f"Could not read {p.name}.\nThe file may be damaged.\n\n({err})") from err
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise MeshLoadError(f"{p.name} has no triangles, so there is nothing to show.")

    mesh.apply_scale(UNIT_SCALE[units])
    flat = tuple(float(v) for v in mesh.bounds.reshape(-1))
    report = MeshReport(
        name=p.stem,
        path=str(p),
        units=units,
        triangles=int(len(mesh.faces)),
        bounds_m=flat,
        watertight=bool(mesh.is_watertight),
    )
    biggest = max(report.size_m)
    if units == "m" and biggest > TOO_BIG_M:
        report.suggest_units = "mm"
        report.unit_message = (
            f"This object is {biggest:.1f} m across. That is very large. "
            "The file is probably in millimetres."
        )
    elif units == "mm" and biggest < TOO_SMALL_M:
        report.suggest_units = "m"
        report.unit_message = (
            f"This object is only {biggest * 1000:.2f} mm across. That is very small. "
            "The file is probably in metres."
        )
    if not report.watertight:
        report.warnings.append(
            "The mesh has holes or open edges. Path generation later needs a closed mesh."
        )
    return mesh, report
