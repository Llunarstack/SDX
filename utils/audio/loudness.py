"""Loudness helpers v0: RMS / peak metrics for stem routing (numpy waveforms)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LoudnessReport:
    rms: float
    peak: float
    crest_db: float

    def to_dict(self) -> dict[str, float]:
        return {"rms": self.rms, "peak": self.peak, "crest_db": self.crest_db}


def analyze_mono(samples: np.ndarray) -> LoudnessReport:
    x = np.asarray(samples, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return LoudnessReport(0.0, 0.0, 0.0)
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    crest = 20.0 * np.log10((peak + 1e-12) / (rms + 1e-12))
    return LoudnessReport(rms=rms, peak=peak, crest_db=float(crest))


def normalize_peak(samples: np.ndarray, *, peak: float = 0.9) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float64)
    p = float(np.max(np.abs(x))) + 1e-12
    return (x * (peak / p)).astype(np.float32)
