"""Per-channel RGB statistics for immune / conservation scans."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class RGBStats:
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    min: tuple[int, int, int]
    max: tuple[int, int, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def rgb_stats(img: Image.Image) -> RGBStats:
    arr = np.asarray(img.convert("RGB"), dtype=np.float64)
    mean = tuple(float(x) for x in arr.reshape(-1, 3).mean(axis=0))
    std = tuple(float(x) for x in arr.reshape(-1, 3).std(axis=0))
    amin = tuple(int(x) for x in arr.reshape(-1, 3).min(axis=0))
    amax = tuple(int(x) for x in arr.reshape(-1, 3).max(axis=0))
    return RGBStats(mean=mean, std=std, min=amin, max=amax)  # type: ignore[arg-type]


def stats_delta(a: RGBStats, b: RGBStats) -> float:
    """L2 distance between means (quick conservation proxy)."""
    return float(np.linalg.norm(np.asarray(a.mean) - np.asarray(b.mean)))
