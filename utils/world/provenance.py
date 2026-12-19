"""Visual provenance graph v0: record tools, sources, and transforms for a project."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass
class ProvenanceNode:
    id: str
    kind: str  # source | tool | model | asset | export
    label: str
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProvenanceEdge:
    src: str
    dst: str
    relation: str  # derived_from | edited_by | conditioned_on | exported_as

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProvenanceGraph:
    nodes: list[ProvenanceNode] = field(default_factory=list)
    edges: list[ProvenanceEdge] = field(default_factory=list)
    created_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def add_node(self, node: ProvenanceNode) -> None:
        self.nodes.append(node)

    def add_edge(self, edge: ProvenanceEdge) -> None:
        self.edges.append(edge)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "sdx.provenance.v0",
            "created_utc": self.created_utc,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
        }


def save_provenance(path: str | Path, graph: ProvenanceGraph) -> Path:
    p = Path(path)
    p.write_text(json.dumps(graph.to_dict(), indent=2), encoding="utf-8")
    return p


def load_provenance(path: str | Path) -> ProvenanceGraph:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    g = ProvenanceGraph(created_utc=str(data.get("created_utc") or ""))
    g.nodes = [
        ProvenanceNode(id=n["id"], kind=n["kind"], label=n["label"], meta=dict(n.get("meta") or {}))
        for n in data.get("nodes") or []
    ]
    g.edges = [ProvenanceEdge(src=e["src"], dst=e["dst"], relation=e["relation"]) for e in data.get("edges") or []]
    return g
