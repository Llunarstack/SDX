"""Proxy SNR from signal vs noise-floor estimate (dB)."""

from __future__ import annotations

import math

import numpy as np

from utils.audio.noise_floor import noise_floor
from utils.audio.rms import rms


def snr_proxy(x: np.ndarray, *, eps: float = 1e-12) -> float:
    sig = max(rms(x), eps)
    noise = max(noise_floor(x), eps)
    return 20.0 * math.log10(sig / noise)
