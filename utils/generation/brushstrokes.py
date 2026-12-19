"""Neural Brushstroke Renderer v0: editable stroke sequences (not a paint simulator yet).

Stores stroke lists that can be rasterized with Pillow for sketch→paint previews.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


@dataclass
class Stroke:
    points: list[list[float]]  # [[x,y], ...]
    width: float = 2.0
    color: list[int] = field(default_factory=lambda: [0, 0, 0, 255])
    opacity: float = 1.0
    kind: str = "ink"  # ink | brush | chalk

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StrokeSequence:
    width: int
    height: int
    strokes: list[Stroke] = field(default_factory=list)
    stage: str = "sketch"  # sketch | block-in | shading | detail

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "sdx.strokes.v0",
            "width": self.width,
            "height": self.height,
            "stage": self.stage,
            "strokes": [s.to_dict() for s in self.strokes],
        }


def rasterize(seq: StrokeSequence) -> Image.Image:
    canvas = Image.new("RGBA", (seq.width, seq.height), (255, 255, 255, 0))
    draw = ImageDraw.Draw(canvas)
    for s in seq.strokes:
        if len(s.points) < 2:
            continue
        flat = [tuple(map(float, p)) for p in s.points]
        col = tuple(s.color[:3]) + (int(255 * s.opacity),)
        draw.line(flat, fill=col, width=max(1, int(s.width)))
    return canvas


def demo_sketch(width: int = 256, height: int = 256) -> StrokeSequence:
    seq = StrokeSequence(width=width, height=height, stage="sketch")
    cx, cy = width / 2, height / 2
    seq.strokes.append(
        Stroke(
            points=[[cx - 40, cy - 60], [cx + 40, cy - 60], [cx + 40, cy + 40], [cx - 40, cy + 40], [cx - 40, cy - 60]],
            width=2,
        )
    )
    seq.strokes.append(Stroke(points=[[cx - 20, cy - 20], [cx + 20, cy - 10]], width=2, color=[20, 20, 20, 255]))
    return seq


def save_strokes(path: str | Path, seq: StrokeSequence) -> Path:
    p = Path(path)
    p.write_text(json.dumps(seq.to_dict(), indent=2), encoding="utf-8")
    return p
