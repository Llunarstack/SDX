"""Heuristic watermark / corner logo detector for immune + QC (not a watermark remover)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class WatermarkHint:
    corner: str
    contrast: float
    suspicious: bool

    def to_dict(self) -> dict:
        return {"corner": self.corner, "contrast": self.contrast, "suspicious": self.suspicious}


def scan_corners(image: Image.Image, *, frac: float = 0.12, contrast_thresh: float = 0.18) -> list[WatermarkHint]:
    arr = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    h, w = arr.shape
    fh, fw = max(2, int(h * frac)), max(2, int(w * frac))
    regions = {
        "tl": arr[:fh, :fw],
        "tr": arr[:fh, -fw:],
        "bl": arr[-fh:, :fw],
        "br": arr[-fh:, -fw:],
    }
    global_std = float(arr.std()) + 1e-6
    hints: list[WatermarkHint] = []
    for name, patch in regions.items():
        c = float(patch.std()) / global_std
        hints.append(
            WatermarkHint(corner=name, contrast=c, suspicious=c > contrast_thresh and float(patch.mean()) > 0.55)
        )
    return hints
