"""Visual Thought Tokens v0: discrete learned-slot placeholders for pre-render reasoning.

CPU/numpy structure for composing abstract visual concepts before expensive rendering.
Not a trained VQ-VAE — a typed token graph the planner / proof system can manipulate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

TokenKind = Literal[
    "object",
    "relation",
    "occlusion",
    "reflection",
    "focus",
    "contradiction",
    "composition",
    "transform",
    "uncertain",
]


@dataclass
class ThoughtToken:
    id: str
    kind: TokenKind
    payload: dict[str, Any] = field(default_factory=dict)
    links: list[str] = field(default_factory=list)
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ThoughtGraph:
    tokens: list[ThoughtToken] = field(default_factory=list)

    def add(self, token: ThoughtToken) -> ThoughtToken:
        self.tokens.append(token)
        return token

    def by_kind(self, kind: TokenKind) -> list[ThoughtToken]:
        return [t for t in self.tokens if t.kind == kind]

    def to_dict(self) -> dict[str, Any]:
        return {"schema": "sdx.thought.v0", "tokens": [t.to_dict() for t in self.tokens]}


def thoughts_from_proof_and_world(
    world_objects: list[dict[str, Any]], proof_items: list[dict[str, Any]]
) -> ThoughtGraph:
    g = ThoughtGraph()
    for o in world_objects:
        g.add(
            ThoughtToken(
                id=f"tok_{o.get('id')}",
                kind="object",
                payload={"label": o.get("label"), "bbox": o.get("bbox")},
                confidence=1.0 - float(o.get("uncertainty") or 0.0),
            )
        )
    for i, item in enumerate(proof_items):
        kind = str(item.get("kind") or "")
        if kind == "relation":
            g.add(ThoughtToken(id=f"rel_{i}", kind="relation", payload=item.get("evidence") or {}))
        elif kind == "text":
            g.add(ThoughtToken(id=f"text_{i}", kind="focus", payload=item.get("evidence") or {}))
        elif item.get("status") == "uncertain":
            g.add(
                ThoughtToken(
                    id=f"unc_{i}",
                    kind="uncertain",
                    payload={"requirement": item.get("requirement")},
                    confidence=0.4,
                )
            )
    return g
