"""Signal-to-noise ratio helpers for codec / AudioDiT eval scaffolds."""

from __future__ import annotations

import numpy as np


def snr_db(reference: np.ndarray, estimate: np.ndarray, *, eps: float = 1e-12) -> float:
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    est = np.asarray(estimate, dtype=np.float64).reshape(-1)
    n = min(ref.size, est.size)
    if n == 0:
        return float("-inf")
    ref, est = ref[:n], est[:n]
    noise = ref - est
    p_sig = float(np.mean(ref * ref))
    p_noise = float(np.mean(noise * noise))
    return float(10.0 * np.log10((p_sig + eps) / (p_noise + eps)))
