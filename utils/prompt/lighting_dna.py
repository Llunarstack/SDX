"""Lighting DNA v0: estimate key/fill/rim proxies from an image for Style Genome reuse."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class LightingDNA:
    key_azimuth_deg: float = 45.0
    key_elevation_deg: float = 35.0
    contrast: float = 0.5
    warmth: float = 0.0
    tags: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LightingDNA:
        return cls(
            key_azimuth_deg=float(d.get("key_azimuth_deg", 45.0)),
            key_elevation_deg=float(d.get("key_elevation_deg", 35.0)),
            contrast=float(d.get("contrast", 0.5)),
            warmth=float(d.get("warmth", 0.0)),
            tags=[str(t) for t in (d.get("tags") or [])],
            meta=dict(d.get("meta") or {}),
        )


def extract_lighting_dna(image: Image.Image) -> LightingDNA:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    gray = arr.mean(axis=2)
    h, w = gray.shape
    # Quadrant brightness → azimuth
    q = [
        float(gray[: h // 2, : w // 2].mean()),
        float(gray[: h // 2, w // 2 :].mean()),
        float(gray[h // 2 :, : w // 2].mean()),
        float(gray[h // 2 :, w // 2 :].mean()),
    ]
    # 0=TL,1=TR,2=BL,3=BR
    idx = int(np.argmax(q))
    az_map = {0: 135.0, 1: 45.0, 2: 225.0, 3: 315.0}
    top = float(gray[: h // 2, :].mean())
    bot = float(gray[h // 2 :, :].mean())
    elev = float(np.clip(20 + (top - bot) * 80, 5, 80))
    contrast = float(np.clip(gray.std() * 2.5, 0.05, 1.0))
    warmth = float(np.clip((arr[..., 0].mean() - arr[..., 2].mean()) * 2.0, -1.0, 1.0))
    tags = []
    if contrast > 0.55:
        tags.append("dramatic")
    if elev > 55:
        tags.append("top-light")
    if warmth > 0.2:
        tags.append("warm-key")
    elif warmth < -0.2:
        tags.append("cool-key")
    return LightingDNA(
        key_azimuth_deg=az_map[idx],
        key_elevation_deg=elev,
        contrast=contrast,
        warmth=warmth,
        tags=tags,
        meta={"source": "heuristic_v0", "quadrants": q},
    )


def save_lighting_dna(dna: LightingDNA, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"schema": "sdx.lighting_dna.v0", **dna.to_dict()}, indent=2), encoding="utf-8")
    return out


def load_lighting_dna(path: str | Path) -> LightingDNA:
    return LightingDNA.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
