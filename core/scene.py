"""Step 15: obstacles (simple boxes, spheres and cylinders) that MoveIt must plan around. No Qt and no ROS in here."""
from __future__ import annotations

import math
from dataclasses import dataclass

KIND_BOX, KIND_SPHERE, KIND_CYLINDER = "box", "sphere", "cylinder"
KINDS = (KIND_BOX, KIND_SPHERE, KIND_CYLINDER)
DIM_NAMES = {KIND_BOX: ("size X", "size Y", "size Z"), KIND_SPHERE: ("radius",), KIND_CYLINDER: ("radius", "height")}
MIN_SIZE_M = 0.005
MAX_SIZE_M = 5.0


class SceneError(ValueError):
    pass


@dataclass
class Obstacle:
    name: str
    kind: str
    position: tuple          # (x, y, z) of the centre, metres, in the robot base frame
    size: tuple              # box: (x, y, z); sphere: (radius,); cylinder: (radius, height). metres.

    def __post_init__(self) -> None:
        self.position = tuple(float(v) for v in self.position)
        self.size = tuple(float(v) for v in self.size)
        self.validate()

    def validate(self) -> None:
        if not self.name or not self.name.strip():
            raise SceneError("An obstacle needs a name.")
        if self.kind not in KINDS:
            raise SceneError(f"Unknown obstacle kind '{self.kind}'. Use one of: {', '.join(KINDS)}.")
        if len(self.position) != 3 or not all(math.isfinite(v) for v in self.position):
            raise SceneError("The position has to be three numbers (x, y, z).")
        if len(self.size) != len(DIM_NAMES[self.kind]):
            raise SceneError(f"A {self.kind} needs {len(DIM_NAMES[self.kind])} size value(s): "
                             f"{', '.join(DIM_NAMES[self.kind])}.")
        for label, v in zip(DIM_NAMES[self.kind], self.size):
            if not math.isfinite(v) or not (MIN_SIZE_M <= v <= MAX_SIZE_M):
                raise SceneError(f"The {label} has to be between {MIN_SIZE_M * 1000:g} mm and {MAX_SIZE_M:g} m.")

    def primitive(self) -> tuple[int, list]:
        """(shape_msgs/SolidPrimitive type, dimensions) for MoveIt: BOX=1 [x,y,z], SPHERE=2 [r], CYLINDER=3 [height, r]."""
        if self.kind == KIND_BOX:
            return 1, list(self.size)
        if self.kind == KIND_SPHERE:
            return 2, [self.size[0]]
        return 3, [self.size[1], self.size[0]]

    def bounds(self) -> tuple:
        """Axis-aligned bounds (xmin, xmax, ymin, ymax, zmin, zmax)."""
        x, y, z = self.position
        if self.kind == KIND_BOX:
            hx, hy, hz = (v / 2 for v in self.size)
        elif self.kind == KIND_SPHERE:
            hx = hy = hz = self.size[0]
        else:
            hx = hy = self.size[0]
            hz = self.size[1] / 2
        return (x - hx, x + hx, y - hy, y + hy, z - hz, z + hz)

    def to_dict(self) -> dict:
        return {"name": self.name, "kind": self.kind, "position": list(self.position), "size": list(self.size)}

    @staticmethod
    def from_dict(d: dict) -> "Obstacle":
        try:
            return Obstacle(str(d["name"]), str(d["kind"]), tuple(d["position"]), tuple(d["size"]))
        except (KeyError, TypeError) as err:
            raise SceneError(f"An obstacle in the file is incomplete ({err}).") from err


def unique_name(existing, base: str) -> str:
    names = set(existing)
    if base not in names:
        return base
    i = 2
    while f"{base}_{i}" in names:
        i += 1
    return f"{base}_{i}"
