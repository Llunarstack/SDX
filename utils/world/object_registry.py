"""World object registry: stable IDs across edits for Object DNA / temporal memory."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RegisteredObject:
    id: str
    label: str
    aliases: list[str] = field(default_factory=list)
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ObjectRegistry:
    objects: dict[str, RegisteredObject] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "sdx.object_registry.v0",
            "objects": {k: v.to_dict() for k, v in self.objects.items()},
        }

    def upsert(self, obj_id: str, label: str, **meta: Any) -> RegisteredObject:
        if obj_id in self.objects:
            o = self.objects[obj_id]
            o.label = label or o.label
            o.last_seen = time.time()
            o.meta.update(meta)
            return o
        o = RegisteredObject(id=obj_id, label=label, meta=dict(meta))
        self.objects[obj_id] = o
        return o

    def resolve_alias(self, name: str) -> RegisteredObject | None:
        n = name.strip().lower()
        for o in self.objects.values():
            if o.label.lower() == n or n in {a.lower() for a in o.aliases}:
                return o
        return None


def save_registry(reg: ObjectRegistry, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(reg.to_dict(), indent=2), encoding="utf-8")
    return out


def load_registry(path: str | Path) -> ObjectRegistry:
    p = Path(path)
    if not p.is_file():
        return ObjectRegistry()
    d = json.loads(p.read_text(encoding="utf-8"))
    reg = ObjectRegistry()
    for k, v in (d.get("objects") or {}).items():
        reg.objects[k] = RegisteredObject(
            id=str(v.get("id") or k),
            label=str(v.get("label") or k),
            aliases=[str(a) for a in (v.get("aliases") or [])],
            first_seen=float(v.get("first_seen") or time.time()),
            last_seen=float(v.get("last_seen") or time.time()),
            meta=dict(v.get("meta") or {}),
        )
    return reg
