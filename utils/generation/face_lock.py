"""Face consistency helpers v0: crop/normalize face boxes for ObjectSpace identity locks.

Heuristic box packing only — no face detector weights shipped here. Callers supply boxes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from PIL import Image


@dataclass
class FaceBox:
    x0: int
    y0: int
    x1: int
    y1: int
    identity: str = "face"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def width(self) -> int:
        return max(1, self.x1 - self.x0)

    @property
    def height(self) -> int:
        return max(1, self.y1 - self.y0)


def clamp_box(box: FaceBox, width: int, height: int) -> FaceBox:
    x0 = max(0, min(width - 1, box.x0))
    y0 = max(0, min(height - 1, box.y0))
    x1 = max(x0 + 1, min(width, box.x1))
    y1 = max(y0 + 1, min(height, box.y1))
    return FaceBox(x0, y0, x1, y1, identity=box.identity)


def crop_face(image: Image.Image, box: FaceBox, *, size: int = 128, pad: float = 0.15) -> Image.Image:
    w, h = image.size
    box = clamp_box(box, w, h)
    pw = int(box.width * pad)
    ph = int(box.height * pad)
    x0 = max(0, box.x0 - pw)
    y0 = max(0, box.y0 - ph)
    x1 = min(w, box.x1 + pw)
    y1 = min(h, box.y1 + ph)
    return image.crop((x0, y0, x1, y1)).resize((size, size), Image.Resampling.LANCZOS)


def face_histogram_signature(image: Image.Image, box: FaceBox) -> list[float]:
    """Coarse RGB histogram signature (12 bins) for identity drift checks."""
    crop = crop_face(image, box, size=64)
    hist = crop.histogram()
    # 256*3 → 12 bins (4 per channel)
    sig: list[float] = []
    for ch in range(3):
        base = ch * 256
        for b in range(4):
            chunk = hist[base + b * 64 : base + (b + 1) * 64]
            sig.append(float(sum(chunk)))
    total = sum(sig) or 1.0
    return [v / total for v in sig]


def signature_distance(a: list[float], b: list[float]) -> float:
    n = min(len(a), len(b))
    return float(sum(abs(a[i] - b[i]) for i in range(n)))
