"""Neural information conservation v0: measure what must stay unchanged across an edit.

Compares before/after RGB (and optional masks) and reports drift outside the edit region.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class ConservationReport:
    protected_mae: float
    edited_mae: float
    protected_psnr: float
    ok: bool
    threshold: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _to_f32(img: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(img, Image.Image):
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    else:
        arr = np.asarray(img, dtype=np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
    return arr


def measure_conservation(
    before: Image.Image | np.ndarray,
    after: Image.Image | np.ndarray,
    edit_mask: Image.Image | np.ndarray | None = None,
    *,
    threshold: float = 0.04,
) -> ConservationReport:
    """Protected region = outside edit_mask (or full frame if mask is None → edited_mae=protected)."""
    a = _to_f32(before)
    b = _to_f32(after)
    if a.shape != b.shape:
        raise ValueError("before/after shape mismatch")
    if edit_mask is None:
        mae = float(np.abs(a - b).mean())
        psnr = 10.0 * np.log10(1.0 / (mae**2 + 1e-12))
        return ConservationReport(mae, mae, float(psnr), mae <= threshold, threshold)
    if isinstance(edit_mask, Image.Image):
        m = np.asarray(edit_mask.convert("L").resize((a.shape[1], a.shape[0])), dtype=np.float32) / 255.0
    else:
        m = np.asarray(edit_mask, dtype=np.float32)
        if m.max() > 1.5:
            m = m / 255.0
        if m.shape[:2] != a.shape[:2]:
            m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((a.shape[1], a.shape[0]))) / 255.0
    edit = m >= 0.5
    prot = ~edit
    if not prot.any():
        edited = float(np.abs(a - b).mean())
        return ConservationReport(0.0, edited, 99.0, True, threshold)
    prot_mae = float(np.abs(a[prot] - b[prot]).mean())
    edited_mae = float(np.abs(a[edit] - b[edit]).mean()) if edit.any() else 0.0
    psnr = float(10.0 * np.log10(1.0 / (prot_mae**2 + 1e-12)))
    return ConservationReport(prot_mae, edited_mae, psnr, prot_mae <= threshold, threshold)
