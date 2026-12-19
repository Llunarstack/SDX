"""Neural Object DNA v0: persistent object identity packs for cross-generation reuse.

Stores geometry proxies (mask fingerprint), color/material stats, and semantic labels.
Not a 3D asset — a portable identity record for locking/reusing subjects.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class ObjectDNA:
    id: str
    label: str
    mask_hash: str
    color_hist: list[float]
    bbox: list[int] | None = None
    material_tags: list[str] = field(default_factory=list)
    articulation: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["format"] = "sdxobject"
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ObjectDNA:
        return cls(
            id=str(d["id"]),
            label=str(d.get("label") or ""),
            mask_hash=str(d.get("mask_hash") or ""),
            color_hist=[float(x) for x in (d.get("color_hist") or [])],
            bbox=([int(v) for v in d["bbox"]] if d.get("bbox") else None),
            material_tags=[str(x) for x in (d.get("material_tags") or [])],
            articulation=dict(d.get("articulation") or {}),
            meta=dict(d.get("meta") or {}),
            version=int(d.get("version") or 1),
        )


def _mask_hash(mask: Image.Image) -> str:
    m = np.asarray(mask.convert("L").resize((64, 64), Image.Resampling.NEAREST)) >= 128
    return hashlib.sha1(m.tobytes()).hexdigest()[:16]


def _color_hist(image: Image.Image, mask: Image.Image, bins: int = 6) -> list[float]:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    m = np.asarray(mask.convert("L").resize(image.size, Image.Resampling.NEAREST)) >= 128
    if not m.any():
        return [0.0] * (bins * 3)
    pix = arr[m]
    hist: list[float] = []
    for c in range(3):
        h, _ = np.histogram(pix[:, c], bins=bins, range=(0, 256), density=True)
        hist.extend(h.tolist())
    s = sum(hist) + 1e-8
    return [float(x / s) for x in hist]


def extract_object_dna(
    image: Image.Image,
    mask: Image.Image,
    *,
    object_id: str,
    label: str = "",
    bbox: list[int] | None = None,
    material_tags: list[str] | None = None,
) -> ObjectDNA:
    return ObjectDNA(
        id=object_id,
        label=label,
        mask_hash=_mask_hash(mask),
        color_hist=_color_hist(image, mask),
        bbox=bbox,
        material_tags=list(material_tags or []),
        meta={"source": "extract_object_dna_v0"},
    )


def identity_similarity(a: ObjectDNA, b: ObjectDNA) -> float:
    """0..1 similarity from mask hash equality + histogram overlap."""
    hash_score = 1.0 if a.mask_hash == b.mask_hash else 0.0
    if not a.color_hist or not b.color_hist or len(a.color_hist) != len(b.color_hist):
        hist_score = 0.0
    else:
        hist_score = 1.0 - 0.5 * sum(abs(x - y) for x, y in zip(a.color_hist, b.color_hist, strict=True))
        hist_score = max(0.0, min(1.0, hist_score))
    return 0.55 * hash_score + 0.45 * hist_score


def save_object_dna(path: str | Path, dna: ObjectDNA) -> Path:
    p = Path(path)
    p.write_text(json.dumps(dna.to_dict(), indent=2), encoding="utf-8")
    return p


def load_object_dna(path: str | Path) -> ObjectDNA:
    return ObjectDNA.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
