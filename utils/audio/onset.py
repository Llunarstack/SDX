"""Simple onset / energy-peak helpers for phoneme and beat alignment scaffolds."""

from __future__ import annotations

import numpy as np


def frame_energy(x: np.ndarray, *, frame: int = 512, hop: int = 256) -> np.ndarray:
    """Return per-frame RMS energy for mono ``x``."""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if len(x) < frame:
        x = np.pad(x, (0, frame - len(x)))
    n = 1 + (len(x) - frame) // hop
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        chunk = x[i * hop : i * hop + frame]
        out[i] = float(np.sqrt(np.mean(chunk * chunk) + 1e-12))
    return out


def detect_onsets(
    x: np.ndarray,
    *,
    sr: int = 22050,
    frame: int = 512,
    hop: int = 256,
    threshold: float = 0.15,
    min_gap_sec: float = 0.05,
) -> list[float]:
    """Energy-flux onset times in seconds (heuristic, not ML)."""
    eng = frame_energy(x, frame=frame, hop=hop)
    if len(eng) < 2:
        return []
    flux = np.maximum(0.0, np.diff(eng))
    peak = float(flux.max()) + 1e-8
    norm = flux / peak
    min_gap = max(1, int(min_gap_sec * sr / hop))
    times: list[float] = []
    last = -min_gap
    for i, v in enumerate(norm):
        if v >= threshold and (i - last) >= min_gap:
            times.append(float((i + 1) * hop / sr))
            last = i
    return times
