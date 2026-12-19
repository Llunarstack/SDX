"""Mistake-first learning: synthetic images with known localized defects + labels."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw

DefectKind = Literal[
    "extra_finger_stub",
    "bad_reflection",
    "warped_text",
    "missing_shadow",
    "duplicate_object",
    "perspective_break",
]


@dataclass
class MistakeExample:
    id: str
    defect: DefectKind
    image: str
    clean_image: str | None
    bbox: list[int]
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _base(size: tuple[int, int] = (128, 96)) -> Image.Image:
    img = Image.new("RGB", size, (220, 220, 225))
    d = ImageDraw.Draw(img)
    d.rectangle([0, size[1] // 2, size[0], size[1]], fill=(180, 190, 170))
    return img


def synthesize_mistake(out_dir: str | Path, defect: DefectKind, example_id: str) -> MistakeExample:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clean = _base()
    bad = clean.copy()
    d = ImageDraw.Draw(bad)
    bbox = [40, 30, 90, 70]
    if defect == "extra_finger_stub":
        d.ellipse([50, 35, 80, 65], fill=(240, 200, 180))
        d.rectangle([78, 45, 95, 52], fill=(240, 200, 180))  # extra stub
        bbox = [50, 35, 95, 65]
    elif defect == "warped_text":
        d.text((20, 40), "CAFE", fill=(10, 10, 10))
        # scribble over to simulate garbled letters
        d.line([(20, 42), (70, 55), (25, 58)], fill=(10, 10, 10), width=2)
        bbox = [18, 38, 75, 62]
    elif defect == "missing_shadow":
        d.ellipse([40, 30, 80, 60], fill=(200, 40, 40))
        bbox = [40, 30, 80, 60]
    elif defect == "duplicate_object":
        d.ellipse([30, 30, 55, 55], fill=(40, 40, 200))
        d.ellipse([58, 30, 83, 55], fill=(40, 40, 200))
        bbox = [30, 30, 83, 55]
    elif defect == "bad_reflection":
        d.rectangle([20, 20, 60, 70], fill=(100, 140, 200))
        d.rectangle([70, 20, 110, 70], fill=(200, 80, 80))  # wrong reflection color
        bbox = [70, 20, 110, 70]
    elif defect == "perspective_break":
        d.polygon([(20, 70), (60, 40), (100, 75), (30, 80)], fill=(120, 120, 120))
        bbox = [20, 40, 100, 80]
    else:
        raise ValueError(defect)
    clean_path = out / f"{example_id}_clean.png"
    bad_path = out / f"{example_id}_bad.png"
    clean.save(clean_path)
    bad.save(bad_path)
    ex = MistakeExample(example_id, defect, bad_path.name, clean_path.name, bbox, "synthetic_v0")
    (out / f"{example_id}.json").write_text(json.dumps(ex.to_dict(), indent=2), encoding="utf-8")
    return ex


def synthesize_bank(out_dir: str | Path) -> list[MistakeExample]:
    out = Path(out_dir)
    kinds: list[DefectKind] = [
        "extra_finger_stub",
        "warped_text",
        "missing_shadow",
        "duplicate_object",
        "bad_reflection",
        "perspective_break",
    ]
    examples = [synthesize_mistake(out, k, f"m_{i:02d}_{k}") for i, k in enumerate(kinds)]
    (out / "manifest.json").write_text(
        json.dumps({"schema": "sdx.mistakes.v0", "examples": [e.to_dict() for e in examples]}, indent=2),
        encoding="utf-8",
    )
    return examples
