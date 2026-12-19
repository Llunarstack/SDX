"""Neural Visual Instruction Set v0: named ops on structured visual state (not Python wrappers only).

Each op mutates WorldIR / LayerStack / constraints in-memory. Pixel backends are optional hooks.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from utils.world.schema import LayerStack, WorldState


@dataclass
class VisualState:
    world: WorldState
    layers: LayerStack | None = None
    layer_images: dict[str, Any] | None = None
    meta: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.meta is None:
            self.meta = {}


OpFn = Callable[[VisualState, dict[str, Any]], VisualState]

OPS: dict[str, OpFn] = {}


def op(name: str) -> Callable[[OpFn], OpFn]:
    def deco(fn: OpFn) -> OpFn:
        OPS[name] = fn
        return fn

    return deco


@op("CREATE_OBJECT")
def create_object(state: VisualState, args: dict[str, Any]) -> VisualState:
    from utils.world.schema import WorldObject

    oid = str(args.get("id") or f"obj_{len(state.world.objects):03d}")
    state.world.objects.append(
        WorldObject(
            id=oid,
            semantic_class=str(args.get("semantic_class") or "object"),
            label=str(args.get("label") or ""),
            bbox=args.get("bbox"),
            locks=list(args.get("locks") or []),
        )
    )
    return state


@op("PRESERVE_IDENTITY")
def preserve_identity(state: VisualState, args: dict[str, Any]) -> VisualState:
    oid = str(args["id"])
    obj = state.world.by_id(oid)
    if obj and "identity" not in obj.locks:
        obj.locks.append("identity")
    return state


@op("LOCK_COMPOSITION")
def lock_composition(state: VisualState, args: dict[str, Any]) -> VisualState:
    state.meta = dict(state.meta or {})
    state.meta["composition_locked"] = True
    state.meta["composition_lock_args"] = dict(args)
    return state


@op("CHANGE_MATERIAL")
def change_material(state: VisualState, args: dict[str, Any]) -> VisualState:
    oid = str(args["id"])
    mat = str(args.get("material") or "")
    obj = state.world.by_id(oid)
    if obj and "material" not in obj.locks:
        tags = [t for t in obj.material_tags if t != mat]
        tags.append(mat)
        obj.material_tags = tags
    return state


@op("VERIFY_GEOMETRY")
def verify_geometry(state: VisualState, args: dict[str, Any]) -> VisualState:
    state.meta = dict(state.meta or {})
    state.meta["geometry_verified"] = True
    state.meta["geometry_notes"] = list(args.get("notes") or [])
    return state


@op("RESTORE_REGION")
def restore_region(state: VisualState, args: dict[str, Any]) -> VisualState:
    """Mark a layer/region for restore from snapshot id (pixel restore is caller's job)."""
    state.meta = dict(state.meta or {})
    state.meta.setdefault("restore_queue", []).append(dict(args))
    return state


def run_program(state: VisualState, program: list[dict[str, Any]]) -> VisualState:
    for step in program:
        name = str(step.get("op") or "")
        if name not in OPS:
            raise KeyError(f"unknown visual op {name!r}; have {sorted(OPS)}")
        state = OPS[name](state, dict(step.get("args") or {}))
    return state
