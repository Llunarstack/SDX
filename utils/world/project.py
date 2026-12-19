"""``.sdx`` project v0: folder with ``project.json``, RGB, layers, masks, optional controls."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image

from utils.world.schema import (
    SCHEMA_PROJECT_V0,
    LayerStack,
    WorldState,
    layer_stack_from_dict,
    world_state_from_dict,
)


@dataclass
class SdxProjectV0:
    prompt: str = ""
    negative_prompt: str = ""
    seed: int | None = None
    rgb_ref: str = "rgb.png"
    world: WorldState = field(default_factory=WorldState)
    layers: LayerStack | None = None
    typography: list[dict[str, Any]] = field(default_factory=list)
    controls: dict[str, str] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    root: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_PROJECT_V0,
            "format": "sdx",
            "version": 0,
            "prompt": self.prompt,
            "negative_prompt": self.negative_prompt,
            "seed": self.seed,
            "rgb_ref": self.rgb_ref,
            "world": self.world.to_dict(),
            "layers": (self.layers.to_dict() if self.layers is not None else None),
            "typography": list(self.typography),
            "controls": dict(self.controls),
            "provenance": dict(self.provenance),
        }


def _ensure_provenance(prov: dict[str, Any]) -> dict[str, Any]:
    out = dict(prov)
    out.setdefault("created_utc", datetime.now(UTC).isoformat())
    out.setdefault("generator", "sdx")
    out.setdefault("tools", [])
    return out


def save_project(
    root: str | Path,
    project: SdxProjectV0,
    *,
    rgb: Image.Image | None = None,
    layer_images: dict[str, Image.Image] | None = None,
) -> Path:
    """Write ``root/project.json`` and optional RGB / layer PNGs. Returns the project root."""
    root_p = Path(root)
    if root_p.suffix.lower() == ".sdx" and not root_p.exists():
        root_p.mkdir(parents=True, exist_ok=True)
    else:
        root_p.mkdir(parents=True, exist_ok=True)

    (root_p / "layers").mkdir(exist_ok=True)
    (root_p / "masks").mkdir(exist_ok=True)
    (root_p / "controls").mkdir(exist_ok=True)
    (root_p / "history").mkdir(exist_ok=True)

    project.provenance = _ensure_provenance(project.provenance)
    project.root = root_p

    if rgb is not None:
        rgb_path = root_p / project.rgb_ref
        rgb_path.parent.mkdir(parents=True, exist_ok=True)
        rgb.convert("RGB").save(rgb_path, format="PNG")

    if layer_images and project.layers is not None:
        for L in project.layers.layers:
            img = layer_images.get(L.id)
            if img is None:
                continue
            ref = L.rgba_ref or f"layers/{L.id}.png"
            L.rgba_ref = ref
            out = root_p / ref
            out.parent.mkdir(parents=True, exist_ok=True)
            img.save(out, format="PNG")

    (root_p / "project.json").write_text(
        json.dumps(project.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return root_p


def load_project(root: str | Path) -> SdxProjectV0:
    root_p = Path(root)
    meta_path = root_p / "project.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"missing project.json under {root_p}")
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    layers_raw = data.get("layers")
    layers = layer_stack_from_dict(layers_raw) if isinstance(layers_raw, dict) else None
    return SdxProjectV0(
        prompt=str(data.get("prompt") or ""),
        negative_prompt=str(data.get("negative_prompt") or ""),
        seed=(int(data["seed"]) if data.get("seed") is not None else None),
        rgb_ref=str(data.get("rgb_ref") or "rgb.png"),
        world=world_state_from_dict(data.get("world") or {}),
        layers=layers,
        typography=[dict(x) for x in (data.get("typography") or []) if isinstance(x, dict)],
        controls={str(k): str(v) for k, v in (data.get("controls") or {}).items()},
        provenance=dict(data.get("provenance") or {}),
        root=root_p,
    )


def copy_control_into_project(root: str | Path, name: str, src: str | Path) -> str:
    """Copy a control PNG into ``controls/`` and return the relative ref."""
    root_p = Path(root)
    dest_rel = f"controls/{name}.png"
    dest = root_p / dest_rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return dest_rel
