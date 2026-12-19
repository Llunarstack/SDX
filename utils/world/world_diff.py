"""Diff two WorldIR / scene graphs for transaction reviews."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from utils.world.scene_graph import SceneGraph


@dataclass
class GraphDiff:
    added_nodes: list[str] = field(default_factory=list)
    removed_nodes: list[str] = field(default_factory=list)
    added_edges: list[str] = field(default_factory=list)
    removed_edges: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "added_nodes": list(self.added_nodes),
            "removed_nodes": list(self.removed_nodes),
            "added_edges": list(self.added_edges),
            "removed_edges": list(self.removed_edges),
        }

    @property
    def empty(self) -> bool:
        return not (self.added_nodes or self.removed_nodes or self.added_edges or self.removed_edges)


def diff_graphs(a: SceneGraph, b: SceneGraph) -> GraphDiff:
    a_ids = {n.id for n in a.nodes}
    b_ids = {n.id for n in b.nodes}
    a_edges = {f"{e.src}:{e.rel}:{e.dst}" for e in a.edges}
    b_edges = {f"{e.src}:{e.rel}:{e.dst}" for e in b.edges}
    return GraphDiff(
        added_nodes=sorted(b_ids - a_ids),
        removed_nodes=sorted(a_ids - b_ids),
        added_edges=sorted(b_edges - a_edges),
        removed_edges=sorted(a_edges - b_edges),
    )
