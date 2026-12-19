"""Frame continuity audits for video (CPU, no tracker dependency).

Scores consecutive RGB frames for sudden mean/edge jumps that often indicate
identity or lighting breaks. Complements ``temporal_memory`` (object-level).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class ContinuityHit:
    frame_a: int
    frame_b: int
    kind: str  # mean_jump | edge_jump | luma_flash
    score: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rgb(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.float32)


def _luma(arr: np.ndarray) -> np.ndarray:
    return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]


def _edge_energy(luma: np.ndarray) -> float:
    gx = np.abs(luma[:, 1:] - luma[:, :-1]).mean()
    gy = np.abs(luma[1:, :] - luma[:-1, :]).mean()
    return float(gx + gy)


def score_pair(
    a: Image.Image,
    b: Image.Image,
    *,
    mean_thresh: float = 40.0,
    edge_ratio: float = 2.5,
    flash_thresh: float = 55.0,
) -> list[ContinuityHit]:
    """Compare two frames; return zero or more continuity hits."""
    ra, rb = _rgb(a), _rgb(b)
    if ra.shape != rb.shape:
        raise ValueError(f"frame size mismatch {ra.shape} vs {rb.shape}")
    hits: list[ContinuityHit] = []
    mean_delta = float(np.abs(ra.mean(axis=(0, 1)) - rb.mean(axis=(0, 1))).mean())
    if mean_delta >= mean_thresh:
        hits.append(
            ContinuityHit(0, 1, "mean_jump", mean_delta, f"rgb mean delta {mean_delta:.1f}")
        )
    la, lb = _luma(ra), _luma(rb)
    ea, eb = _edge_energy(la), _edge_energy(lb)
    ratio = max(ea, eb) / max(min(ea, eb), 1e-3)
    if ratio >= edge_ratio and abs(eb - ea) > 5.0:
        hits.append(
            ContinuityHit(0, 1, "edge_jump", float(abs(eb - ea)), f"edge {ea:.2f}->{eb:.2f}")
        )
    flash = float(np.abs(la.mean() - lb.mean()))
    if flash >= flash_thresh:
        hits.append(ContinuityHit(0, 1, "luma_flash", flash, f"luma flash {flash:.1f}"))
    return hits


def audit_sequence(
    frames: list[Image.Image],
    *,
    mean_thresh: float = 40.0,
    edge_ratio: float = 2.5,
    flash_thresh: float = 55.0,
) -> list[ContinuityHit]:
    """Walk consecutive pairs and tag frame indices."""
    out: list[ContinuityHit] = []
    for i in range(len(frames) - 1):
        for hit in score_pair(
            frames[i],
            frames[i + 1],
            mean_thresh=mean_thresh,
            edge_ratio=edge_ratio,
            flash_thresh=flash_thresh,
        ):
            hit.frame_a = i
            hit.frame_b = i + 1
            out.append(hit)
    return out
