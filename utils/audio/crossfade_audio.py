"""Equal-power crossfade between two mono clips."""

from __future__ import annotations

import numpy as np

from utils.audio.fade import fade_envelope


def crossfade(a: np.ndarray, b: np.ndarray, *, fade: int = 256) -> np.ndarray:
    """Join ``a`` then ``b`` with ``fade`` overlapping samples."""
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    fade = int(min(fade, len(a), len(b)))
    if fade <= 0:
        return np.concatenate([a, b]).astype(np.float32)
    env_out = fade_envelope(fade, fade_out=fade, curve="equal_power")
    env_in = fade_envelope(fade, fade_in=fade, curve="equal_power")
    head = a[:-fade] if fade < len(a) else np.zeros(0, dtype=np.float32)
    mid = a[-fade:] * env_out + b[:fade] * env_in
    tail = b[fade:]
    return np.concatenate([head, mid, tail]).astype(np.float32)
