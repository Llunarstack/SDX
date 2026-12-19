"""Invert magnitude spectrograms (Griffin–Lim scaffold). Untrained audio product gate.

Gives a deterministic round-trip path for AudioDiT magnitude patches. Phase is
recovered iteratively; quality is heuristic — not a neural vocoder.
"""

from __future__ import annotations

import numpy as np


def istft_overlap_add(
    frames: np.ndarray,
    *,
    hop: int,
    window: np.ndarray | None = None,
) -> np.ndarray:
    """Overlap-add real frames ``(T, frame)`` into a 1-D signal."""
    frames = np.asarray(frames, dtype=np.float32)
    if frames.ndim != 2:
        raise ValueError(f"expected (T, frame), got {frames.shape}")
    n_frames, frame = frames.shape
    window = np.ones(frame, dtype=np.float32) if window is None else np.asarray(window, dtype=np.float32)
    length = hop * (n_frames - 1) + frame
    out = np.zeros(length, dtype=np.float32)
    norm = np.zeros(length, dtype=np.float32)
    for i in range(n_frames):
        start = i * hop
        out[start : start + frame] += frames[i] * window
        norm[start : start + frame] += window * window
    norm = np.maximum(norm, 1e-8)
    return out / norm


def griffin_lim(
    mag: np.ndarray,
    *,
    frame: int | None = None,
    hop: int | None = None,
    iters: int = 16,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Reconstruct a waveform from magnitude spectrogram ``(F, T)`` via Griffin–Lim.

    ``F`` must be ``frame // 2 + 1``. If ``frame`` is omitted it is inferred as
    ``2 * (F - 1)``. Returns float32 mono.
    """
    mag = np.asarray(mag, dtype=np.float32)
    if mag.ndim != 2:
        raise ValueError(f"expected (F, T), got {mag.shape}")
    f_bins, n_frames = mag.shape
    if frame is None:
        frame = 2 * (f_bins - 1)
    if hop is None:
        hop = frame // 2
    if frame // 2 + 1 != f_bins:
        raise ValueError(f"F={f_bins} incompatible with frame={frame}")
    rng = rng or np.random.default_rng(0)
    window = np.hanning(frame).astype(np.float32)
    phase = rng.uniform(-np.pi, np.pi, size=mag.shape).astype(np.float32)
    signal = np.zeros(hop * (n_frames - 1) + frame, dtype=np.float32)
    for _ in range(max(1, iters)):
        stft = mag * np.exp(1j * phase)
        # inverse rFFT per frame → (T, frame)
        frames = np.fft.irfft(stft.T, n=frame, axis=1).astype(np.float32)
        signal = istft_overlap_add(frames * window[None, :], hop=hop, window=window)
        # re-analyze
        from training.audio_spectrogram import frame_signal

        re_frames = frame_signal(signal, frame=frame, hop=hop)
        if re_frames.shape[0] < n_frames:
            pad = np.zeros((n_frames - re_frames.shape[0], frame), dtype=np.float32)
            re_frames = np.concatenate([re_frames, pad], axis=0)
        re_frames = re_frames[:n_frames]
        re_stft = np.fft.rfft(re_frames * window[None, :], axis=1)
        phase = np.angle(re_stft).T.astype(np.float32)
    return signal.astype(np.float32)
