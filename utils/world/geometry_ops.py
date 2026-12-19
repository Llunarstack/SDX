"""Neural Geometry Compiler v0: structured geometry operation programs (executable as data).

Not Blender itself — a reversible op list that a Blender adapter or mesh backend can run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

OpName = Literal[
    "create_primitive",
    "extrude",
    "inset",
    "bevel",
    "boolean",
    "mirror",
    "subdivide",
    "revolve",
    "sculpt",
    "remesh",
    "unwrap",
    "rig",
]


@dataclass
class GeometryOp:
    op: OpName
    args: dict[str, Any] = field(default_factory=dict)
    id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GeometryProgram:
    name: str
    ops: list[GeometryOp] = field(default_factory=list)

    def add(self, op: OpName, **args: Any) -> GeometryOp:
        g = GeometryOp(op=op, args=args, id=f"op_{len(self.ops):03d}")
        self.ops.append(g)
        return g

    def to_dict(self) -> dict[str, Any]:
        return {"schema": "sdx.geometry_program.v0", "name": self.name, "ops": [o.to_dict() for o in self.ops]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GeometryProgram:
        prog = cls(name=str(d.get("name") or "geom"))
        for row in d.get("ops") or []:
            prog.ops.append(GeometryOp(op=row["op"], args=dict(row.get("args") or {}), id=str(row.get("id") or "")))
        return prog


def chair_program() -> GeometryProgram:
    """Example function-first sketch: seat + legs (illustrative op sequence)."""
    p = GeometryProgram("simple_chair")
    p.add("create_primitive", shape="cube", size=[0.5, 0.05, 0.5], name="seat")
    p.add("create_primitive", shape="cylinder", radius=0.03, depth=0.45, name="leg_fl")
    p.add("create_primitive", shape="cylinder", radius=0.03, depth=0.45, name="leg_fr")
    p.add("create_primitive", shape="cylinder", radius=0.03, depth=0.45, name="leg_bl")
    p.add("create_primitive", shape="cylinder", radius=0.03, depth=0.45, name="leg_br")
    p.add("create_primitive", shape="cube", size=[0.5, 0.4, 0.05], name="back")
    return p
