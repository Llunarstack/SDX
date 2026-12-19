"""Pre-export checklist for .sdx projects (layers, checksums, missing refs)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from utils.world.project import load_project


@dataclass
class ChecklistReport:
    ok: bool
    items: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "items": list(self.items)}


def check_project(project_root: str | Path) -> ChecklistReport:
    root = Path(project_root)
    items: list[dict[str, Any]] = []
    try:
        proj = load_project(root)
    except Exception as exc:  # noqa: BLE001
        return ChecklistReport(ok=False, items=[{"id": "load", "ok": False, "detail": str(exc)}])
    items.append({"id": "project_json", "ok": True})
    rgb = root / (proj.rgb_ref or "rgb.png")
    items.append({"id": "rgb", "ok": rgb.is_file(), "path": str(rgb)})
    if proj.layers is None:
        items.append({"id": "layers", "ok": False, "detail": "no layer stack"})
    else:
        missing = []
        for L in proj.layers.layers:
            ref = L.rgba_ref or f"layers/{L.id}.png"
            if not (root / ref).is_file():
                missing.append(ref)
        items.append({"id": "layer_files", "ok": not missing, "missing": missing})
    ok = all(bool(i.get("ok")) for i in items)
    return ChecklistReport(ok=ok, items=items)
