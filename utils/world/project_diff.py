"""Diff two ``.sdx`` project manifests (layer names / object ids / meta keys)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ProjectDiff:
    only_a: list[str] = field(default_factory=list)
    only_b: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def empty(self) -> bool:
        return not (self.only_a or self.only_b or self.changed)


def _layer_names(project: Any) -> set[str]:
    stack = getattr(project, "layers", None) or getattr(project, "layer_stack", None)
    if stack is None and isinstance(project, dict):
        stack = project.get("layers") or project.get("layer_stack")
    names: set[str] = set()
    layers = getattr(stack, "layers", stack) if stack is not None else []
    if isinstance(layers, dict):
        layers = list(layers.values())
    for layer in layers or []:
        if isinstance(layer, dict):
            names.add(str(layer.get("name") or layer.get("id") or ""))
        else:
            names.add(str(getattr(layer, "name", None) or getattr(layer, "id", "") or ""))
    names.discard("")
    return names


def diff_projects(
    a: Any, b: Any, *, hashes_a: dict[str, str] | None = None, hashes_b: dict[str, str] | None = None
) -> ProjectDiff:
    na, nb = _layer_names(a), _layer_names(b)
    changed: list[str] = []
    if hashes_a is not None and hashes_b is not None:
        for name in sorted(na & nb):
            if hashes_a.get(name) != hashes_b.get(name):
                changed.append(name)
    return ProjectDiff(
        only_a=sorted(na - nb),
        only_b=sorted(nb - na),
        changed=changed,
    )


def diff_project_paths(path_a: str | Path, path_b: str | Path) -> ProjectDiff:
    from utils.world.project import load_project

    return diff_projects(load_project(path_a), load_project(path_b))
