"""Generative Immune System v0: early failure predictors from intermediate latents / RGB.

Lightweight heuristics — not a trained classifier. Flags patterns associated with
common defects (flat regions / extreme saturation / duplicated structure proxies)
so callers can rewind or spend more steps. Calibrate before trusting in production.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch
from PIL import Image


@dataclass
class ImmuneAlert:
    kind: str
    score: float
    message: str
    region: list[int] | None = None  # optional bbox

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ImmuneReport:
    alerts: list[ImmuneAlert] = field(default_factory=list)
    intervene: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"alerts": [a.to_dict() for a in self.alerts], "intervene": self.intervene}


def scan_rgb(image: Image.Image | np.ndarray, *, intervene_threshold: float = 0.75) -> ImmuneReport:
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    else:
        arr = np.asarray(image, dtype=np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
    alerts: list[ImmuneAlert] = []
    # Oversaturation
    cmax, cmin = arr.max(-1), arr.min(-1)
    sat = (cmax - cmin) / (cmax + 1e-6)
    sat_score = float((sat > 0.92).mean())
    if sat_score > 0.15:
        alerts.append(ImmuneAlert("oversaturation", sat_score, f"high-sat fraction={sat_score:.3f}"))
    # Plastic flatness: low local variance
    luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    # block variance
    h, w = luma.shape
    bh, bw = max(1, h // 16), max(1, w // 16)
    flat = 0
    blocks = 0
    for y in range(0, h - bh + 1, bh):
        for x in range(0, w - bw + 1, bw):
            blocks += 1
            if float(luma[y : y + bh, x : x + bw].std()) < 0.02:
                flat += 1
    flat_score = flat / max(1, blocks)
    if flat_score > 0.35:
        alerts.append(ImmuneAlert("over_smoothing", flat_score, f"flat_blocks={flat_score:.3f}"))
    # Near-duplicate vertical halves (cheap symmetry / clone proxy)
    mid = w // 2
    if mid > 4:
        left, right = luma[:, :mid], np.flip(luma[:, w - mid :], axis=1)
        m = min(left.shape[1], right.shape[1])
        a = left[:, :m].ravel()
        b = right[:, :m].ravel()
        if float(a.std()) > 1e-6 and float(b.std()) > 1e-6:
            corr = float(np.corrcoef(a, b)[0, 1])
            if np.isfinite(corr) and corr > 0.98:
                alerts.append(ImmuneAlert("symmetry_clone", corr, f"half_corr={corr:.3f}"))
    # Corner watermark / logo proxy
    try:
        from utils.generation.watermark_detect import scan_corners

        pil = image if isinstance(image, Image.Image) else Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
        for hint in scan_corners(pil):
            if hint.suspicious:
                alerts.append(
                    ImmuneAlert("watermark_corner", float(hint.contrast), f"suspicious_{hint.corner}")
                )
    except Exception:
        pass
    intervene = any(a.score >= intervene_threshold for a in alerts) or len(alerts) >= 2
    return ImmuneReport(alerts=alerts, intervene=intervene)


def scan_latent(x: torch.Tensor, *, intervene_threshold: float = 0.8) -> ImmuneReport:
    """Latent-space heuristics on NCHW tensor (uses first batch element)."""
    if not torch.is_tensor(x) or x.ndim != 4:
        return ImmuneReport()
    z = x[0].detach().float().cpu().numpy()  # C,H,W
    energy = np.sqrt((z**2).mean(axis=0))
    alerts: list[ImmuneAlert] = []
    # Dead zones
    dead = float((energy < 1e-3).mean())
    if dead > 0.2:
        alerts.append(ImmuneAlert("latent_dead_zones", dead, f"dead={dead:.3f}"))
    # Explosion
    peak = float(np.abs(z).max())
    if peak > 50:
        alerts.append(ImmuneAlert("latent_explosion", min(1.0, peak / 100.0), f"peak={peak:.1f}"))
    intervene = any(a.score >= intervene_threshold for a in alerts)
    return ImmuneReport(alerts=alerts, intervene=intervene)
