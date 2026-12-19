"""Material DNA v0: factorized surface descriptors for ObjectSpace / Style Genome.

Extracts coarse material tags from image statistics (not a BRDF estimator).
Serializable as ``.sdxmat`` JSON for reuse across shots.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class MaterialDNA:
    roughness: float = 0.5
    metalness: float = 0.0
    specular: float = 0.5
    albedo_rgb: tuple[float, float, float] = (0.5, 0.5, 0.5)
    tags: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["albedo_rgb"] = list(self.albedo_rgb)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MaterialDNA:
        albedo = d.get("albedo_rgb") or (0.5, 0.5, 0.5)
        return cls(
            roughness=float(d.get("roughness", 0.5)),
            metalness=float(d.get("metalness", 0.0)),
            specular=float(d.get("specular", 0.5)),
            albedo_rgb=(float(albedo[0]), float(albedo[1]), float(albedo[2])),
            tags=[str(t) for t in (d.get("tags") or [])],
            meta=dict(d.get("meta") or {}),
        )


def extract_material_dna(image: Image.Image) -> MaterialDNA:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    mean = arr.reshape(-1, 3).mean(axis=0)
    # Local contrast proxy → roughness; saturation → metalness/specular heuristic
    gray = arr.mean(axis=2)
    # Downsample-ish via block std
    h, w = gray.shape
    ys, xs = max(1, h // 16), max(1, w // 16)
    blocks = gray[: ys * 16, : xs * 16].reshape(ys, 16, xs, 16).mean(axis=(1, 3))
    roughness = float(np.clip(blocks.std() * 4.0, 0.05, 0.95))
    sat = float(np.clip(arr.std(axis=2).mean() * 3.0, 0.0, 1.0))
    metalness = float(np.clip(1.0 - sat, 0.0, 0.8)) if mean.mean() > 0.45 else 0.05
    specular = float(np.clip(0.3 + (1.0 - roughness) * 0.5, 0.1, 0.95))
    tags: list[str] = []
    if roughness > 0.65:
        tags.append("matte")
    elif roughness < 0.25:
        tags.append("glossy")
    if metalness > 0.4:
        tags.append("metallic")
    if mean.mean() < 0.2:
        tags.append("dark")
    return MaterialDNA(
        roughness=roughness,
        metalness=metalness,
        specular=specular,
        albedo_rgb=(float(mean[0]), float(mean[1]), float(mean[2])),
        tags=tags,
        meta={"source": "heuristic_v0"},
    )


def save_material_dna(dna: MaterialDNA, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema": "sdx.material_dna.v0", **dna.to_dict()}
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def load_material_dna(path: str | Path) -> MaterialDNA:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return MaterialDNA.from_dict(d)
