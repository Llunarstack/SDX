"""Hard constraint tracker for generation (counts, text, locked properties).

Separates must-hold requirements from soft aesthetic preferences.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

ConstraintKind = Literal["count", "text", "color", "lock", "bbox", "custom"]


@dataclass
class HardConstraint:
    id: str
    kind: ConstraintKind
    spec: dict[str, Any]
    required: bool = True
    status: str = "open"  # open | satisfied | violated | uncertain

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ConstraintSet:
    items: list[HardConstraint] = field(default_factory=list)

    def add(self, c: HardConstraint) -> None:
        self.items.append(c)

    def locks_for(self, object_id: str) -> list[str]:
        out = []
        for c in self.items:
            if c.kind == "lock" and c.spec.get("target") == object_id:
                out.extend(c.spec.get("properties") or [])
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"schema": "sdx.constraints.v0", "items": [c.to_dict() for c in self.items]}

    @classmethod
    def from_proof(cls, proof_items: list[dict[str, Any]]) -> ConstraintSet:
        cs = cls()
        for i, item in enumerate(proof_items):
            kind = str(item.get("kind") or "custom")
            ck: ConstraintKind = kind if kind in ("count", "text", "color") else "custom"
            cs.add(
                HardConstraint(
                    id=str(item.get("id") or f"c{i}"),
                    kind=ck,
                    spec={"requirement": item.get("requirement"), **(item.get("evidence") or {})},
                    required=True,
                    status=str(item.get("status") or "open"),
                )
            )
        return cs
