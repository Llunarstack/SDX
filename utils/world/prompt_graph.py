"""Prompt graph: break a complex prompt into nodes (subjects, attrs, relations) for WorldIR."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from utils.world.scene_graph import SceneGraph


@dataclass
class PromptGraphResult:
    graph: SceneGraph
    tokens: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"graph": self.graph.to_dict(), "tokens": list(self.tokens)}


_REL = (
    (" on ", "on"),
    (" under ", "under"),
    (" beside ", "beside"),
    (" behind ", "behind"),
    (" in front of ", "in_front_of"),
    (" holding ", "holding"),
    (" wearing ", "wearing"),
)


def parse_prompt_graph(prompt: str) -> PromptGraphResult:
    """Very small English heuristic parser — not a linguistic model."""
    p = " " + re.sub(r"\s+", " ", prompt.strip().lower()) + " "
    g = SceneGraph(meta={"prompt": prompt})
    # Split on commas / and for noun-ish chunks
    chunks = [c.strip() for c in re.split(r",| and ", prompt) if c.strip()]
    ids: list[str] = []
    for i, chunk in enumerate(chunks[:12]):
        nid = f"p{i}"
        g.add_node(nid, chunk[:80])
        ids.append(nid)
    # Relation scan on full string
    for lit, rel in _REL:
        if lit in p:
            # connect first two nodes if present
            if len(ids) >= 2:
                g.add_edge(ids[0], rel, ids[1])
            break
    tokens = re.findall(r"[a-zA-Z0-9']+", prompt.lower())
    return PromptGraphResult(graph=g, tokens=tokens)
