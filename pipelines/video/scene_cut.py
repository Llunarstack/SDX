"""Hard cut detection via mean absolute frame delta thresholds."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class Cut:
    index: int  # frame index of the first frame AFTER the cut
    score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _delta(a: Image.Image, b: Image.Image) -> float:
    ra = np.asarray(a.convert("RGB"), dtype=np.float32)
    rb = np.asarray(b.convert("RGB"), dtype=np.float32)
    if ra.shape != rb.shape:
        raise ValueError("frame size mismatch")
    return float(np.mean(np.abs(ra - rb)))


def detect_cuts(
    frames: list[Image.Image],
    *,
    thresh: float = 35.0,
) -> list[Cut]:
    cuts: list[Cut] = []
    for i in range(len(frames) - 1):
        score = _delta(frames[i], frames[i + 1])
        if score >= thresh:
            cuts.append(Cut(index=i + 1, score=score))
    return cuts
