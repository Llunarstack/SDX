"""Block-matching optical-flow proxy (CPU). Not a learned RAFT/GMFlow model.

Useful for continuity audits and motion DNA sketches when a real flow net is absent.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class FlowStats:
    mean_mag: float
    max_mag: float
    mean_dx: float
    mean_dy: float
    grid: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _luma(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]


def block_flow(
    a: Image.Image,
    b: Image.Image,
    *,
    block: int = 8,
    search: int = 4,
) -> tuple[np.ndarray, np.ndarray, FlowStats]:
    """Return ``(dx, dy)`` grids and aggregate stats via SSD block matching."""
    la, lb = _luma(a), _luma(b)
    if la.shape != lb.shape:
        raise ValueError(f"size mismatch {la.shape} vs {lb.shape}")
    h, w = la.shape
    ys = list(range(0, h - block + 1, block))
    xs = list(range(0, w - block + 1, block))
    dy = np.zeros((len(ys), len(xs)), dtype=np.float32)
    dx = np.zeros_like(dy)
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            ref = la[y : y + block, x : x + block]
            best = 1e18
            bdx = bdy = 0
            for oy in range(-search, search + 1):
                for ox in range(-search, search + 1):
                    yy, xx = y + oy, x + ox
                    if yy < 0 or xx < 0 or yy + block > h or xx + block > w:
                        continue
                    cand = lb[yy : yy + block, xx : xx + block]
                    err = float(np.mean((ref - cand) ** 2))
                    if err < best:
                        best = err
                        bdx, bdy = ox, oy
            dx[iy, ix] = bdx
            dy[iy, ix] = bdy
    mag = np.sqrt(dx * dx + dy * dy)
    stats = FlowStats(
        mean_mag=float(mag.mean()) if mag.size else 0.0,
        max_mag=float(mag.max()) if mag.size else 0.0,
        mean_dx=float(dx.mean()) if dx.size else 0.0,
        mean_dy=float(dy.mean()) if dy.size else 0.0,
        grid=block,
    )
    return dx, dy, stats
