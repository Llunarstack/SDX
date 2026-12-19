"""Detect held frames (near-duplicate consecutive frames) for edit timing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class HoldSpan:
    start: int
    end: int  # inclusive
    mean_delta: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def length(self) -> int:
        return self.end - self.start + 1


def _mean_abs(a: Image.Image, b: Image.Image) -> float:
    ra = np.asarray(a.convert("RGB"), dtype=np.float32)
    rb = np.asarray(b.convert("RGB"), dtype=np.float32)
    if ra.shape != rb.shape:
        raise ValueError("frame size mismatch")
    return float(np.mean(np.abs(ra - rb)))


def detect_holds(
    frames: list[Image.Image],
    *,
    delta_thresh: float = 2.5,
    min_len: int = 2,
) -> list[HoldSpan]:
    """Return spans where consecutive frame deltas stay below ``delta_thresh``."""
    if len(frames) < 2:
        return []
    deltas = [_mean_abs(frames[i], frames[i + 1]) for i in range(len(frames) - 1)]
    spans: list[HoldSpan] = []
    i = 0
    while i < len(deltas):
        if deltas[i] > delta_thresh:
            i += 1
            continue
        j = i
        acc = deltas[i]
        while j + 1 < len(deltas) and deltas[j + 1] <= delta_thresh:
            j += 1
            acc += deltas[j]
        length = j - i + 2  # frames involved
        if length >= min_len:
            spans.append(HoldSpan(start=i, end=j + 1, mean_delta=acc / (j - i + 1)))
        i = j + 1
    return spans
