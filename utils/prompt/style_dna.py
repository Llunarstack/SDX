"""Factorized Style DNA v0: interpretable style attributes + portable ``.sdxstyle`` files.

Builds on Style Genome text/embedding work without requiring weight updates.
Attribute extraction from a reference image is heuristic (color stats, edge energy,
saturation) — honest CPU approximation until a trained style encoder ships.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class StyleDNA:
    name: str
    attributes: dict[str, float] = field(default_factory=dict)
    reference: str | None = None
    content_leakage_check: bool = False
    requires_weight_updates: bool = False
    notes: list[str] = field(default_factory=list)
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "sdxstyle",
            "version": self.version,
            "name": self.name,
            "attributes": {k: round(float(v), 4) for k, v in self.attributes.items()},
            "reference": self.reference,
            "content_leakage_check": self.content_leakage_check,
            "requires_weight_updates": self.requires_weight_updates,
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StyleDNA:
        return cls(
            name=str(d.get("name") or "unnamed"),
            attributes={str(k): float(v) for k, v in (d.get("attributes") or {}).items()},
            reference=(str(d["reference"]) if d.get("reference") else None),
            content_leakage_check=bool(d.get("content_leakage_check", False)),
            requires_weight_updates=bool(d.get("requires_weight_updates", False)),
            notes=[str(x) for x in (d.get("notes") or [])],
            version=int(d.get("version") or 1),
        )


_ATTR_KEYS = (
    "line_thickness",
    "color_saturation",
    "shadow_hardness",
    "brush_texture",
    "edge_sharpness",
    "lighting_contrast",
    "surface_detail",
    "color_temperature",
    "photorealism",
    "visual_complexity",
)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def extract_style_dna(image: Image.Image | str | Path, *, name: str = "extracted") -> StyleDNA:
    """Heuristic factorized attributes from RGB statistics."""
    if not isinstance(image, Image.Image):
        img = Image.open(image).convert("RGB")
        ref = str(image)
    else:
        img = image.convert("RGB")
        ref = None
    # Downscale for speed
    thumb = img.copy()
    thumb.thumbnail((256, 256))
    arr = np.asarray(thumb, dtype=np.float32) / 255.0
    # Saturation via max-min channel spread
    cmax = arr.max(-1)
    cmin = arr.min(-1)
    sat = float(((cmax - cmin) / (cmax + 1e-6)).mean())
    # Contrast via luma std
    luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    contrast = float(luma.std() * 2.5)
    # Edge sharpness via simple gradient magnitude
    gy, gx = np.gradient(luma)
    edge = float(np.sqrt(gx * gx + gy * gy).mean() * 4.0)
    # Color temperature: red-blue mean bias
    temp = float(0.5 + (arr[..., 0].mean() - arr[..., 2].mean()))
    # Complexity: high-frequency energy (box-blur residual)
    k = 3
    pad = np.pad(luma, k // 2, mode="edge")
    from numpy.lib.stride_tricks import sliding_window_view

    windows = sliding_window_view(pad, (k, k))
    low = windows.mean(axis=(-1, -2))
    detail = float(np.abs(luma - low).mean() * 6.0)
    # Photorealism proxy: mid saturation + moderate edges (not a real classifier)
    photo = _clamp01(1.0 - abs(sat - 0.35) - abs(edge - 0.25))

    attrs = {
        "line_thickness": _clamp01(edge * 0.8),
        "color_saturation": _clamp01(sat * 1.2),
        "shadow_hardness": _clamp01(contrast),
        "brush_texture": _clamp01(detail),
        "edge_sharpness": _clamp01(edge),
        "lighting_contrast": _clamp01(contrast),
        "surface_detail": _clamp01(detail),
        "color_temperature": _clamp01(temp),
        "photorealism": photo,
        "visual_complexity": _clamp01(detail * 0.7 + edge * 0.3),
    }
    return StyleDNA(
        name=name,
        attributes=attrs,
        reference=ref,
        notes=["heuristic_cpu_v0", "not a trained style encoder"],
    )


def mix_style_dna(
    a: StyleDNA, b: StyleDNA, weights: dict[str, float] | float = 0.5, *, name: str = "mixed"
) -> StyleDNA:
    """Per-attribute mix. ``weights`` may be a global float (portion of B) or per-key B weights."""
    attrs: dict[str, float] = {}
    keys = set(a.attributes) | set(b.attributes) | set(_ATTR_KEYS)
    for k in keys:
        wa = a.attributes.get(k, 0.5)
        wb = b.attributes.get(k, 0.5)
        t = float(weights[k]) if isinstance(weights, dict) and k in weights else float(weights)  # type: ignore[arg-type]
        t = _clamp01(t)
        attrs[k] = _clamp01((1.0 - t) * wa + t * wb)
    return StyleDNA(name=name, attributes=attrs, notes=["mixed", *a.notes, *b.notes])


def subtract_style_dna(ref: StyleDNA, unwanted: StyleDNA, *, name: str = "subtracted") -> StyleDNA:
    """Nonlinear-ish subtraction: reduce attributes where unwanted is high."""
    attrs = {}
    for k in set(ref.attributes) | set(unwanted.attributes):
        attrs[k] = _clamp01(ref.attributes.get(k, 0.5) * (1.0 - 0.85 * unwanted.attributes.get(k, 0.0)))
    return StyleDNA(name=name, attributes=attrs, notes=["subtracted", *ref.notes])


def save_sdxstyle(path: str | Path, dna: StyleDNA) -> Path:
    p = Path(path)
    if p.suffix.lower() != ".sdxstyle":
        p = p.with_suffix(".sdxstyle")
    p.write_text(json.dumps(dna.to_dict(), indent=2), encoding="utf-8")
    return p


def load_sdxstyle(path: str | Path) -> StyleDNA:
    return StyleDNA.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def attributes_to_prompt_hints(dna: StyleDNA) -> str:
    """Turn high attributes into short prompt fragments (soft conditioning via text)."""
    hints = []
    a = dna.attributes
    if a.get("color_saturation", 0) > 0.65:
        hints.append("vivid saturated colors")
    if a.get("color_saturation", 0) < 0.35:
        hints.append("muted desaturated palette")
    if a.get("edge_sharpness", 0) > 0.6:
        hints.append("crisp sharp edges")
    if a.get("photorealism", 0) > 0.55:
        hints.append("photorealistic")
    elif a.get("photorealism", 0) < 0.35:
        hints.append("illustrative stylized")
    if a.get("brush_texture", 0) > 0.55:
        hints.append("visible brush texture")
    if a.get("lighting_contrast", 0) > 0.6:
        hints.append("high contrast lighting")
    return ", ".join(hints)
