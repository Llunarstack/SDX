"""Versioned dataclasses for Genesis WorldIR (v0).

Round-trip via ``to_dict`` / ``*_from_dict``. Store extensions explicitly inside ``meta``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from graphlib import TopologicalSorter
from typing import Any

SCHEMA_WORLD_V0 = "sdx.world.v0"
SCHEMA_PROJECT_V0 = "sdx.project.v0"

_LOCK_CHOICES = frozenset({"identity", "geometry", "color", "material", "position", "texture"})
_LAYER_KINDS = frozenset(
    {"semantic", "background", "typography", "shadow", "reflection", "adjustment", "latent"}
)


def _unit_interval(x: float) -> float:
    value = float(x)
    if not 0 <= value <= 1:
        raise ValueError("expected a finite value in [0, 1]")
    return value


def _check_schema(data: dict[str, Any]) -> None:
    if not isinstance(data, dict) or data.get("schema", SCHEMA_WORLD_V0) != SCHEMA_WORLD_V0:
        raise ValueError("expected an sdx.world.v0 object")


def _bbox4(raw: Any) -> list[int] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError(f"bbox must be [x0,y0,x1,y1], got {raw!r}")
    x0, y0, x1, y1 = (int(v) for v in raw)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"bbox needs x0<x1 and y0<y1, got {raw!r}")
    return [x0, y0, x1, y1]


@dataclass
class WorldObject:
    id: str
    semantic_class: str
    label: str = ""
    bbox: list[int] | None = None
    mask_ref: str | None = None
    material_tags: list[str] = field(default_factory=list)
    locks: list[str] = field(default_factory=list)
    uncertainty: float = 0.0
    relations: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["schema"] = SCHEMA_WORLD_V0
        return d


def world_object_from_dict(d: dict[str, Any]) -> WorldObject:
    _check_schema(d)
    oid = str(d.get("id") or "").strip()
    if not oid:
        raise ValueError("WorldObject.id is required")
    sem = str(d.get("semantic_class") or "").strip()
    if not sem:
        raise ValueError("WorldObject.semantic_class is required")
    locks = [str(x) for x in (d.get("locks") or [])]
    bad = set(locks) - _LOCK_CHOICES
    if bad:
        raise ValueError(f"unknown locks: {sorted(bad)}")
    return WorldObject(
        id=oid,
        semantic_class=sem,
        label=str(d.get("label") or ""),
        bbox=_bbox4(d.get("bbox")),
        mask_ref=(str(d["mask_ref"]) if d.get("mask_ref") else None),
        material_tags=[str(x) for x in (d.get("material_tags") or [])],
        locks=locks,
        uncertainty=_unit_interval(d.get("uncertainty", 0.0)),
        relations=[dict(x) for x in (d.get("relations") or []) if isinstance(x, dict)],
        meta=dict(d.get("meta") or {}),
    )


@dataclass
class WorldState:
    objects: list[WorldObject] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"schema": SCHEMA_WORLD_V0, "objects": [o.to_dict() for o in self.objects]}

    def by_id(self, oid: str) -> WorldObject | None:
        for o in self.objects:
            if o.id == oid:
                return o
        return None


def world_state_from_dict(d: dict[str, Any]) -> WorldState:
    _check_schema(d)
    objects = [world_object_from_dict(x) for x in d.get("objects", [])]
    ids = {obj.id for obj in objects}
    if len(ids) != len(objects):
        raise ValueError("duplicate object id")
    for obj in objects:
        if any(rel.get("target") not in ids for rel in obj.relations):
            raise ValueError(f"invalid relation target for {obj.id}")
    return WorldState(objects=objects)


@dataclass
class Layer:
    id: str
    name: str
    kind: str = "semantic"
    object_id: str | None = None
    rgba_ref: str | None = None
    opacity: float = 1.0
    visible: bool = True
    z_index: int = 0
    locks: list[str] = field(default_factory=list)
    deps: list[str] = field(default_factory=list)
    dirty_deps: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def layer_from_dict(d: dict[str, Any]) -> Layer:
    lid = str(d.get("id") or "").strip()
    if not lid:
        raise ValueError("Layer.id is required")
    kind = str(d.get("kind") or "semantic")
    if kind not in _LAYER_KINDS:
        raise ValueError(f"unknown layer kind {kind!r}; expected one of {sorted(_LAYER_KINDS)}")
    locks = [str(x) for x in (d.get("locks") or [])]
    bad = set(locks) - _LOCK_CHOICES
    if bad:
        raise ValueError(f"unknown locks: {sorted(bad)}")
    return Layer(
        id=lid,
        name=str(d.get("name") or lid),
        kind=kind,
        object_id=(str(d["object_id"]) if d.get("object_id") else None),
        rgba_ref=(str(d["rgba_ref"]) if d.get("rgba_ref") else None),
        opacity=_unit_interval(d.get("opacity", 1.0)),
        visible=bool(d.get("visible", True)),
        z_index=int(d.get("z_index", 0) or 0),
        locks=locks,
        deps=[str(x) for x in (d.get("deps") or [])],
        dirty_deps=bool(d.get("dirty_deps", False)),
        meta=dict(d.get("meta") or {}),
    )


@dataclass
class LayerStack:
    width: int
    height: int
    layers: list[Layer] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_WORLD_V0,
            "width": int(self.width),
            "height": int(self.height),
            "layers": [layer.to_dict() for layer in self.layers],
        }

    def sorted_layers(self) -> list[Layer]:
        return sorted(self.layers, key=lambda L: (L.z_index, L.id))

    def mark_deps_dirty(self, layer_id: str) -> list[str]:
        """Invalidate outgoing effects transitively in stack order."""
        graph = {layer.id: layer.deps for layer in self.layers}
        seen = {layer_id}
        queue = [layer_id]
        while queue:
            for key in graph[queue.pop()]:
                if key not in seen:
                    queue.append(key)
                    seen.add(key)
        seen.remove(layer_id)
        for layer in self.layers:
            if layer.id in seen:
                layer.dirty_deps = True
        return [layer.id for layer in self.layers if layer.id in seen]


def layer_stack_from_dict(d: dict[str, Any]) -> LayerStack:
    _check_schema(d)
    w, h = int(d.get("width") or 0), int(d.get("height") or 0)
    if w <= 0 or h <= 0:
        raise ValueError("LayerStack width/height must be positive")
    layers = [layer_from_dict(x) for x in (d.get("layers") or [])]
    graph = {layer.id: layer.deps for layer in layers}
    if len(graph) != len(layers) or any(key not in graph for keys in graph.values() for key in keys):
        raise ValueError("duplicate layer id or dangling layer dependency")
    TopologicalSorter(graph).prepare()
    return LayerStack(width=w, height=h, layers=layers)
