"""Film / camera DNA v0: grain, tone curve, and aspect heuristics for Style Genome.

Not a camera simulation product — serializable descriptors for prompt/conditioning reuse.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class FilmDNA:
    grain: float = 0.1
    contrast: float = 1.0
    temperature: float = 0.0  # -1 cool .. +1 warm
    vignette: float = 0.0
    aspect: float = 1.0
    tags: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FilmDNA:
        return cls(
            grain=float(d.get("grain", 0.1)),
            contrast=float(d.get("contrast", 1.0)),
            temperature=float(d.get("temperature", 0.0)),
            vignette=float(d.get("vignette", 0.0)),
            aspect=float(d.get("aspect", 1.0)),
            tags=[str(t) for t in (d.get("tags") or [])],
            meta=dict(d.get("meta") or {}),
        )


def extract_film_dna(image: Image.Image) -> FilmDNA:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    h, w = arr.shape[:2]
    gray = arr.mean(axis=2)
    # High-frequency energy ≈ grain
    blur = gray.copy()
    # Simple box blur via slicing average
    blur[1:-1, 1:-1] = (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]) * 0.25
    hf = float(np.abs(gray - blur).mean())
    grain = float(np.clip(hf * 12.0, 0.0, 1.0))
    p10, p90 = float(np.percentile(gray, 10)), float(np.percentile(gray, 90))
    contrast = float(np.clip((p90 - p10) * 1.5, 0.3, 2.0))
    r, b = float(arr[..., 0].mean()), float(arr[..., 2].mean())
    temperature = float(np.clip((r - b) * 2.0, -1.0, 1.0))
    # Corner vs center
    cy, cx = h // 2, w // 2
    center = float(gray[cy - h // 8 : cy + h // 8, cx - w // 8 : cx + w // 8].mean())
    corners = float(
        np.mean(
            [
                gray[: h // 8, : w // 8].mean(),
                gray[: h // 8, -w // 8 :].mean(),
                gray[-h // 8 :, : w // 8].mean(),
                gray[-h // 8 :, -w // 8 :].mean(),
            ]
        )
    )
    vignette = float(np.clip(center - corners, 0.0, 1.0))
    tags: list[str] = []
    if grain > 0.35:
        tags.append("grainy")
    if contrast > 1.3:
        tags.append("high-contrast")
    if temperature > 0.25:
        tags.append("warm")
    elif temperature < -0.25:
        tags.append("cool")
    if vignette > 0.15:
        tags.append("vignette")
    return FilmDNA(
        grain=grain,
        contrast=contrast,
        temperature=temperature,
        vignette=vignette,
        aspect=float(w) / float(max(1, h)),
        tags=tags,
        meta={"source": "heuristic_v0"},
    )


def apply_film_dna(image: Image.Image, dna: FilmDNA, *, strength: float = 0.5) -> Image.Image:
    """Lightweight preview apply (grain + contrast + temperature + vignette). Not a color pipeline."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    mid = 0.5
    arr = mid + (arr - mid) * (1.0 + (dna.contrast - 1.0) * strength)
    warm = np.array([1.0 + 0.08 * dna.temperature, 1.0, 1.0 - 0.08 * dna.temperature], dtype=np.float32)
    arr = arr * (1.0 + (warm - 1.0) * strength)
    out = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
    if dna.grain > 0:
        from utils.generation.grain import add_grain

        out = add_grain(out, amount=dna.grain * 0.08 * strength, seed=0)
    if dna.vignette > 0:
        from utils.generation.vignette import apply_vignette

        out = apply_vignette(out, strength=dna.vignette * strength)
    return out


def save_film_dna(dna: FilmDNA, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"schema": "sdx.film_dna.v0", **dna.to_dict()}, indent=2), encoding="utf-8")
    return out


def load_film_dna(path: str | Path) -> FilmDNA:
    return FilmDNA.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
