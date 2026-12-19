"""Simple stem mixer with gain and peak normalize."""

from __future__ import annotations

import numpy as np


def mix_stems(
    stems: list[np.ndarray],
    *,
    gains: list[float] | None = None,
    normalize: bool = True,
    peak: float = 0.99,
) -> np.ndarray:
    """Sum mono stems (pad to max length). Returns float32 mono."""
    if not stems:
        return np.zeros(0, dtype=np.float32)
    arrays = [np.asarray(s, dtype=np.float32).reshape(-1) for s in stems]
    n = max(a.shape[0] for a in arrays)
    gains = gains or [1.0] * len(arrays)
    if len(gains) != len(arrays):
        raise ValueError("gains length must match stems")
    out = np.zeros(n, dtype=np.float32)
    for a, g in zip(arrays, gains, strict=True):
        out[: a.shape[0]] += a * float(g)
    if normalize:
        m = float(np.max(np.abs(out))) if out.size else 0.0
        if m > 1e-8:
            out *= float(peak) / m
    return out
