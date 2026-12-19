"""Symbolic scene graph v0: objects + relations for Visual Compiler / WorldIR.

Bridges Blueprint-ish entity lists into a graph usable by proof detectors and
event graphs. Not a learned scene parser.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SceneNode:
    id: str
    label: str
    attrs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SceneEdge:
    src: str
    rel: str
    dst: str
    attrs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SceneGraph:
    nodes: list[SceneNode] = field(default_factory=list)
    edges: list[SceneEdge] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "sdx.scene_graph.v0",
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "meta": dict(self.meta),
        }

    def add_node(self, node_id: str, label: str, **attrs: Any) -> SceneNode:
        n = SceneNode(id=node_id, label=label, attrs=dict(attrs))
        self.nodes.append(n)
        return n

    def add_edge(self, src: str, rel: str, dst: str, **attrs: Any) -> SceneEdge:
        e = SceneEdge(src=src, rel=rel, dst=dst, attrs=dict(attrs))
        self.edges.append(e)
        return e

    def neighbors(self, node_id: str, *, rel: str | None = None) -> list[str]:
        out = []
        for e in self.edges:
            if e.src != node_id:
                continue
            if rel is not None and e.rel != rel:
                continue
            out.append(e.dst)
        return out

    def validate(self) -> list[str]:
        ids = {n.id for n in self.nodes}
        errs = []
        if len(ids) != len(self.nodes):
            errs.append("duplicate node id")
        for e in self.edges:
            if e.src not in ids or e.dst not in ids:
                errs.append(f"edge {e.src}-{e.rel}->{e.dst} refs missing node")
        return errs


def from_labels(labels: list[str], *, relations: list[tuple[str, str, str]] | None = None) -> SceneGraph:
    g = SceneGraph()
    for i, lab in enumerate(labels):
        g.add_node(f"n{i}", lab)
    for src, rel, dst in relations or []:
        g.add_edge(src, rel, dst)
    return g


def save_scene_graph(graph: SceneGraph, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(graph.to_dict(), indent=2), encoding="utf-8")
    return out


def load_scene_graph(path: str | Path) -> SceneGraph:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    g = SceneGraph(meta=dict(d.get("meta") or {}))
    for n in d.get("nodes") or []:
        g.nodes.append(SceneNode(id=str(n["id"]), label=str(n["label"]), attrs=dict(n.get("attrs") or {})))
    for e in d.get("edges") or []:
        g.edges.append(
            SceneEdge(src=str(e["src"]), rel=str(e["rel"]), dst=str(e["dst"]), attrs=dict(e.get("attrs") or {}))
        )
    return g
