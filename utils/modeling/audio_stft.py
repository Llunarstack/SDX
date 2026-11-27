"""Complex-STFT representation for AudioDiT: waveform <-> ``(B, 2*C, F, frames)`` real tensors, exactly invertible.

Why complex STFT and not mel or a neural codec: the model sees and predicts phase, so attacks, decay tails and
stereo/phase coherence survive, and ``torch.istft`` turns the output back into a waveform with no vocoder (spec 13:
a lossy representation caps the fidelity any generator can reach). The cost is dimensionality, which a 1-D DiT over
frames absorbs (every frame is one token, its ``2*C*F`` values are the token's channels).

Values are magnitude-compressed, ``Y = scale * |X|^alpha * e^{i angle X}`` (alpha = 0.5, as in SGMSE / complex
spectral diffusion): raw STFT magnitudes span ~100 dB, so quiet detail and high bands would vanish in an MSE next to
loud low partials. ``scale`` brings typical program material to ~unit variance; it is a calibration knob (measure
``encode(x).std()`` on real data and adjust), stored with each checkpoint so sampling decodes with the same value.
The inverse is exact: ``X = Y |Y|^(1/alpha - 1) / scale^(1/alpha)``.

Also here: WAV read/write through ``scipy.io.wavfile`` (int PCM 8/16/24/32-bit and float WAV; resamples on read).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import gcd
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class STFTRepr:
    """Fixed transform settings. Default 24 kHz, n_fft 1024 / hop 256: 23 Hz bins, 10.7 ms frames, 94 frames/s
    (10 s mono = 938 tokens of 1026 values)."""

    sample_rate: int = 24000
    n_fft: int = 1024
    hop: int = 256
    channels: int = 1
    alpha: float = 0.5
    scale: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1] (the inverse exponent 1/alpha - 1 must be >= 0)")
        if self.n_fft % self.hop:
            raise ValueError("hop must divide n_fft")

    @property
    def freq_bins(self) -> int:
        return self.n_fft // 2 + 1

    @property
    def repr_channels(self) -> int:
        return 2 * self.channels

    def num_frames(self, num_samples: int) -> int:
        return int(num_samples) // self.hop + 1

    def num_samples(self, num_frames: int) -> int:
        return (int(num_frames) - 1) * self.hop

    def to_dict(self) -> dict:
        return asdict(self)

    def _window(self, device: torch.device) -> Tensor:
        return torch.hann_window(self.n_fft, device=device)

    def encode(self, wav: Tensor) -> Tensor:
        """``(B, C, N)`` float waveform in [-1, 1] -> ``(B, 2C, F, frames)``, channels ordered ``[c0.re, c0.im, ...]``."""
        b, c, n = wav.shape
        if c != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {c}")
        x = torch.stft(
            wav.reshape(b * c, n).float(), self.n_fft, self.hop, window=self._window(wav.device), return_complex=True
        )
        mag = x.abs()
        # |X|^(alpha-1) blows up at exact zeros; there X = 0 so the compressed value is 0 too.
        gain = torch.where(mag > 0, mag.clamp_min(1e-30).pow(self.alpha - 1.0), torch.zeros_like(mag))
        y = torch.view_as_real(x * (gain * self.scale))  # (B*C, F, T, 2)
        f, t = y.shape[1], y.shape[2]
        return y.reshape(b, c, f, t, 2).permute(0, 1, 4, 2, 3).reshape(b, 2 * c, f, t)

    def decode(self, rep: Tensor, length: int | None = None) -> Tensor:
        """Inverse of :meth:`encode` (differentiable): ``(B, 2C, F, frames)`` -> ``(B, C, N)``."""
        b, c2, f, t = rep.shape
        c = c2 // 2
        y = torch.view_as_complex(rep.float().reshape(b, c, 2, f, t).permute(0, 1, 3, 4, 2).contiguous())
        p = 1.0 / self.alpha - 1.0
        # p = 1 at alpha 0.5: plain |Y|, whose gradient is finite at 0 (torch uses sgn(0) = 0).
        x = y * (y.abs() if p == 1.0 else y.abs().pow(p)) / (self.scale ** (1.0 / self.alpha))
        n = self.num_samples(t) if length is None else int(length)
        wav = torch.istft(x.reshape(b * c, f, t), self.n_fft, self.hop, window=self._window(rep.device), length=n)
        return wav.reshape(b, c, n)


# --- WAV I/O -------------------------------------------------------------------------------------------------------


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


def write_wav(path: str | Path, wav: np.ndarray | Tensor, sample_rate: int) -> Path:
    """Write ``(C, N)`` float audio as 16-bit PCM (clipped to [-1, 1])."""
    from scipy.io import wavfile

    x = wav.detach().float().cpu().numpy() if isinstance(wav, Tensor) else np.asarray(wav, dtype=np.float32)
    pcm = np.round(np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(out), int(sample_rate), pcm.T if pcm.shape[0] > 1 else pcm[0])
    return out
