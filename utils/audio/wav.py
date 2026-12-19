"""WAV read/write through ``scipy.io.wavfile``: int PCM 8/16/24/32-bit and float WAV, resampled and channel-matched
on read, 16-bit PCM on write. numpy/scipy only, so indexing tools need no torch."""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np


def read_wav(path: str | Path, sample_rate: int, channels: int) -> np.ndarray:
    """``(channels, N)`` float32 in [-1, 1]: integer PCM is scaled by its full range, the rate is resampled
    (polyphase) to ``sample_rate``, mono is duplicated to stereo and stereo averaged to mono when needed."""
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    sr, data = wavfile.read(str(path))
    if data.dtype.kind in "iu":
        info = np.iinfo(data.dtype)
        data = (data.astype(np.float64) - (info.max + info.min + 1) / 2.0) / ((info.max - info.min + 1) / 2.0)
    x = np.asarray(data, dtype=np.float32)
    x = x[None] if x.ndim == 1 else x.T
    if x.shape[0] != channels:
        x = np.repeat(x.mean(0, keepdims=True), channels, axis=0)
    if int(sr) != int(sample_rate):
        g = gcd(int(sr), int(sample_rate))
        x = resample_poly(x, int(sample_rate) // g, int(sr) // g, axis=-1).astype(np.float32)
    return x


def write_wav(path: str | Path, wav, sample_rate: int) -> Path:
    """Write ``(C, N)`` float audio as 16-bit PCM (clipped to [-1, 1])."""
    from scipy.io import wavfile

    x = np.asarray(wav.detach().float().cpu() if hasattr(wav, "detach") else wav, dtype=np.float32)
    pcm = np.round(np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(out), int(sample_rate), pcm.T if pcm.shape[0] > 1 else pcm[0])
    return out
