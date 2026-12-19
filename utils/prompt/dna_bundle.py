"""Bundle Style / Film / Material / Lighting / Emotion DNA into one ``.sdxdna`` package."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from utils.prompt.emotion_dna import EmotionDNA, blend_with_image, from_prompt
from utils.prompt.film_dna import FilmDNA, extract_film_dna
from utils.prompt.lighting_dna import LightingDNA, extract_lighting_dna
from utils.prompt.material_dna import MaterialDNA, extract_material_dna
from utils.prompt.style_dna import extract_style_dna


@dataclass
class DNABundle:
    style: dict[str, Any] = field(default_factory=dict)
    film: FilmDNA | None = None
    material: MaterialDNA | None = None
    lighting: LightingDNA | None = None
    emotion: EmotionDNA | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "sdx.dna_bundle.v0",
            "style": self.style,
            "film": None if self.film is None else self.film.to_dict(),
            "material": None if self.material is None else self.material.to_dict(),
            "lighting": None if self.lighting is None else self.lighting.to_dict(),
            "emotion": None if self.emotion is None else self.emotion.to_dict(),
            "meta": dict(self.meta),
        }


def extract_bundle(image: Image.Image, *, prompt: str = "") -> DNABundle:
    style = extract_style_dna(image)
    style_dict = style.to_dict() if hasattr(style, "to_dict") else dict(style)
    return DNABundle(
        style=style_dict,
        film=extract_film_dna(image),
        material=extract_material_dna(image),
        lighting=extract_lighting_dna(image),
        emotion=blend_with_image(from_prompt(prompt), image),
        meta={"prompt": prompt},
    )


def save_bundle(bundle: DNABundle, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bundle.to_dict(), indent=2), encoding="utf-8")
    return out


def load_bundle(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
