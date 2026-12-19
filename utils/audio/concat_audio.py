"""Concatenate mono clips with optional silence gaps."""

from __future__ import annotations

import numpy as np


def concat_audio(
    clips: list[np.ndarray],
    *,
    gap_samples: int = 0,
) -> np.ndarray:
    if not clips:
        return np.zeros(0, dtype=np.float32)
    parts: list[np.ndarray] = []
    gap = np.zeros(max(0, gap_samples), dtype=np.float32)
    for i, c in enumerate(clips):
        parts.append(np.asarray(c, dtype=np.float32).reshape(-1))
        if i + 1 < len(clips) and gap_samples > 0:
            parts.append(gap)
    return np.concatenate(parts).astype(np.float32)
