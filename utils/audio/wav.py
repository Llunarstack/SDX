"""Audio read/write: WAV through ``scipy.io.wavfile``, and FLAC/OGG/AIFF through optional ``soundfile``.

Integer PCM is scaled to [-1, 1], then resampled and channel-matched. numpy/scipy stay enough for WAV;
``soundfile`` is used only for the extra containers. Write stays 16-bit PCM WAV.
"""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np

_SOUNDFILE_EXTS = {".flac", ".ogg", ".aiff", ".aif", ".mp3"}


def _match_channels_and_rate(x: np.ndarray, sr: int, sample_rate: int, channels: int) -> np.ndarray:
    from scipy.signal import resample_poly

    x = np.asarray(x, dtype=np.float32)
    x = x[None] if x.ndim == 1 else x.T
    if x.shape[0] != channels:
        x = np.repeat(x.mean(0, keepdims=True), channels, axis=0)
    if int(sr) != int(sample_rate):
        g = gcd(int(sr), int(sample_rate))
        x = resample_poly(x, int(sample_rate) // g, int(sr) // g, axis=-1).astype(np.float32)
    return x


def read_wav(path: str | Path, sample_rate: int, channels: int) -> np.ndarray:
    """``(channels, N)`` float32 in [-1, 1]: integer PCM is scaled by its full range, the rate is resampled
    (polyphase) to ``sample_rate``, mono is duplicated to stereo and stereo averaged to mono when needed."""
    from scipy.io import wavfile

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in _SOUNDFILE_EXTS:
        try:
            import soundfile as sf
        except ImportError as exc:
            raise ImportError(f"reading {suffix} needs soundfile: pip install soundfile") from exc
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return _match_channels_and_rate(data, int(sr), sample_rate, channels)

    sr, data = wavfile.read(str(path))
    if data.dtype.kind in "iu":
        info = np.iinfo(data.dtype)
        data = (data.astype(np.float64) - (info.max + info.min + 1) / 2.0) / ((info.max - info.min + 1) / 2.0)
    return _match_channels_and_rate(data, int(sr), sample_rate, channels)


def write_wav(path: str | Path, wav, sample_rate: int) -> Path:
    """Write ``(C, N)`` float audio as 16-bit PCM (clipped to [-1, 1])."""
    from scipy.io import wavfile

    x = np.asarray(wav.detach().float().cpu() if hasattr(wav, "detach") else wav, dtype=np.float32)
    pcm = np.round(np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(out), int(sample_rate), pcm.T if pcm.shape[0] > 1 else pcm[0])
    return out
