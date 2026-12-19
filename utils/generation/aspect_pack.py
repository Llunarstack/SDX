"""Multi-aspect export pack: smart-crop one master into common social aspect ratios."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from utils.generation.smart_crop import smart_crop

COMMON_ASPECTS: dict[str, tuple[int, int]] = {
    "1x1": (1080, 1080),
    "4x5": (1080, 1350),
    "9x16": (1080, 1920),
    "16x9": (1920, 1080),
    "21x9": (2560, 1080),
}


@dataclass
class AspectPackReport:
    written: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"written": dict(self.written)}


def export_aspects(
    image: Image.Image,
    out_dir: str | Path,
    *,
    stem: str = "aspect",
    aspects: dict[str, tuple[int, int]] | None = None,
    scale: float = 0.25,
) -> AspectPackReport:
    """Write crops; ``scale`` shrinks target sizes for tests/previews (1.0 = full)."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    report = AspectPackReport()
    table = aspects or COMMON_ASPECTS
    for name, (w, h) in table.items():
        tw, th = max(1, int(w * scale)), max(1, int(h * scale))
        crop = smart_crop(image, width=tw, height=th)
        path = root / f"{stem}_{name}.png"
        crop.save(path)
        report.written[name] = str(path)
    return report
