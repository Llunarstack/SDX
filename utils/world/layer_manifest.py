"""Layer manifest with checksums for .sdx integrity."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from utils.generation.checksum_image import image_sha256
from utils.world.schema import LayerStack


@dataclass
class LayerManifest:
    width: int
    height: int
    layers: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "sdx.layer_manifest.v0",
            "width": self.width,
            "height": self.height,
            "layers": list(self.layers),
        }


def build_manifest(stack: LayerStack, layer_images: dict[str, Image.Image]) -> LayerManifest:
    rows = []
    for L in stack.sorted_layers():
        img = layer_images.get(L.id)
        rows.append(
            {
                "id": L.id,
                "name": L.name,
                "z_index": L.z_index,
                "sha256": image_sha256(img) if img is not None else None,
                "size": list(img.size) if img is not None else None,
            }
        )
    return LayerManifest(width=stack.width, height=stack.height, layers=rows)


def save_manifest(manifest: LayerManifest, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
    return out
