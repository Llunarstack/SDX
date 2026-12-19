"""Stack mono buffers as rows → (M, N) array."""

from __future__ import annotations

import numpy as np


def stack_mono(*tracks: np.ndarray) -> np.ndarray:
    rows = [np.asarray(t, dtype=np.float32).reshape(-1) for t in tracks]
    if not rows:
        return np.zeros((0, 0), dtype=np.float32)
    n = max(r.size for r in rows)
    out = np.zeros((len(rows), n), dtype=np.float32)
    for i, r in enumerate(rows):
        out[i, : r.size] = r
    return out
