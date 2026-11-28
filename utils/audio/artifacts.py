"""Reference-free artifact metrics for generated audio (numpy/scipy only).

A generator has no "original" to compare against, so each metric measures one failure mode from the clip alone and
is built so that a clean recording of the same content scores at the good end:

  * ``clicks_per_min`` / ``click_ratio``: single-sample discontinuities, i.e. first differences far above the local
    RMS of the first difference (what the surrounding spectrum explains). A sine's largest step is ~1.4x that RMS,
    white noise's ~5x; an isolated click is ~sqrt(window) = ~20x.
  * ``pre_echo_db``: energy that appears in the 30..5 ms before each onset above the background 120..60 ms before
    it, the signature of transient smear (energy leaking backwards from a hit). 0 dB = none.
  * ``noise_floor_dbfs``: level of the quietest 10% of 20 ms frames, i.e. hiss in the gaps. Meaningful when the
    content has gaps; for continuous content it is simply the quietest passage.
  * ``dc_offset``: largest per-channel mean (full scale = 1).
  * ``true_peak_dbtp`` (4x oversampled, BS.1770-4 style) and ``clipped_fraction`` (samples sitting at the rail in
    runs of 2+, the flat tops of hard clipping).

STFT inconsistency (phasiness of a *predicted spectrogram*, which a waveform alone cannot show) lives on
``utils.modeling.audio_stft.STFTRepr.inconsistency``. Onset detection follows the codec bench's spectral-flux
approach (``claude/audio-codec-bench`` branch), re-tuned to anchor on the attack's 50% point so smear does not move
the onset earlier and hide itself.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

EPS = 1e-12


def _mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x.mean(axis=0) if x.ndim == 2 else x


def _db(power_ratio: float) -> float:
    return 10.0 * math.log10(max(power_ratio, EPS))


# --- clicks --------------------------------------------------------------------------------------------------------


def click_metrics(x: np.ndarray, sr: int, *, window_s: float = 0.02, threshold: float = 8.0) -> dict[str, float]:
    """``clicks_per_min``: samples whose step ``|x[n] - x[n-1]|`` exceeds ``threshold`` x the RMS step over the
    surrounding ``window_s``; ``click_ratio``: the largest such ratio (1.4 for a sine, ~5 for white noise)."""
    d = np.abs(np.diff(_mono(x)))
    if d.size == 0:
        return {"clicks_per_min": 0.0, "click_ratio": 0.0}
    local = np.sqrt(uniform_filter1d(d**2, max(3, int(sr * window_s)), mode="reflect"))
    ratio = d / (local + 1e-9 * (d.max() + EPS) + EPS)
    ratio[local < 1e-7] = 0.0  # steps inside digital silence are numerical dust, not clicks
    minutes = d.size / sr / 60.0
    return {"clicks_per_min": float((ratio > threshold).sum() / max(minutes, 1e-9)), "click_ratio": float(ratio.max())}


# --- onsets and pre-echo -------------------------------------------------------------------------------------------


def _envelope(x: np.ndarray, sr: int, win_s: float = 0.001) -> np.ndarray:
    """1 ms RMS envelope, same length as ``x``."""
    return np.sqrt(np.maximum(uniform_filter1d(x**2, max(1, int(sr * win_s))), 0.0))


def detect_onsets(x: np.ndarray, sr: int) -> np.ndarray:
    """Sample indices where events start: spectral-flux peaks (>= 30% of the largest, >= 50 ms apart) on ~10 ms
    windows, each placed where the 1 ms envelope first reaches 50% of the event's peak."""
    x = _mono(x)
    n_fft = 1 << max(4, int(round(math.log2(sr * 0.01))))
    hop = n_fft // 4
    if x.size < n_fft:
        return np.zeros(0, dtype=int)
    _, _, z = signal.stft(x, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    p = np.abs(z) ** 2
    lp = np.log10(p + p.max() * 1e-6 + EPS)
    flux = np.concatenate([[0.0], np.maximum(np.diff(lp, axis=-1), 0.0).sum(axis=0)])
    env = _envelope(x, sr)
    if flux.max() <= 0 or env.max() <= 0:
        return np.zeros(0, dtype=int)
    peaks, _ = signal.find_peaks(flux, height=0.3 * flux.max(), distance=max(1, int(0.05 * sr / hop)))
    onsets: list[int] = []
    ev, bg_lo, bg_hi = int(0.03 * sr), int(0.12 * sr), int(0.03 * sr)
    for k in peaks:
        lo, hi = max(0, k * hop - n_fft), min(x.size, k * hop + n_fft + ev)
        seg = env[lo:hi]
        if seg.size == 0 or seg.max() < 0.01 * env.max():  # a flux bump in a tail, not an event
            continue
        o = lo + int(np.argmax(seg >= 0.5 * seg.max()))
        # An onset is a level jump: the next 30 ms must be >= 10 dB above the 120..30 ms before (steady noise has
        # flux peaks too, but no jump). Before the first 30 ms there is no "before": the file start counts as silence.
        before = x[max(0, o - bg_lo) : max(0, o - bg_hi)]
        if before.size and np.mean(x[o : o + ev] ** 2) < 10.0 * np.mean(before**2):
            continue
        if not onsets or o - onsets[-1] > int(0.02 * sr):
            onsets.append(o)
    return np.asarray(onsets, dtype=int)


def pre_echo_db(x: np.ndarray, sr: int) -> float:
    """Mean over onsets of the pre-onset energy rise (30..5 ms before vs 120..60 ms before, per sample), floored 60
    dB below the event so a hit out of digital silence is not divided by zero. Onsets within 120 ms of the start or
    of the previous onset are skipped. nan without usable onsets."""
    x = _mono(x)
    vals = []
    a, b, c, d, ev = (int(s * sr) for s in (0.12, 0.06, 0.03, 0.005, 0.03))
    prev = -(10**12)
    for on in detect_onsets(x, sr):
        # Needs 120 ms of "before" that is not the previous event still ringing.
        on_ok, prev = on >= a and on - prev >= a, on
        if not on_ok:
            continue
        event = float(np.mean(x[on : on + ev] ** 2))
        floor = event * 1e-6 + EPS
        pre, bg = float(np.mean(x[on - c : on - d] ** 2)), float(np.mean(x[on - a : on - b] ** 2))
        vals.append(max(0.0, _db((pre + floor) / (bg + floor))))
    return float(np.mean(vals)) if vals else float("nan")


# --- level metrics -------------------------------------------------------------------------------------------------


def noise_floor_dbfs(x: np.ndarray, sr: int, *, frame_s: float = 0.02, quantile: float = 0.1) -> float:
    """dBFS RMS of the ``quantile`` quietest ``frame_s`` frames (-120 floor for digital silence)."""
    m = _mono(x)
    n = max(1, int(sr * frame_s))
    frames = m[: (m.size // n) * n].reshape(-1, n) if m.size >= n else m[None]
    rms = np.sqrt(np.mean(frames**2, axis=1))
    return max(-120.0, 20.0 * math.log10(float(np.quantile(rms, quantile)) + EPS))


def dc_offset(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.abs(x.mean(axis=-1)).max())


def true_peak(x: np.ndarray, sr: int) -> float:
    """Linear true peak: max |x| after 4x polyphase oversampling (catches inter-sample overs a sample peak misses).
    Above 96 kHz the signal is already oversampled enough and is read as is."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    if sr > 96000 or x.shape[-1] < 2:
        return float(np.abs(x).max(initial=0.0))
    return float(np.abs(signal.resample_poly(x, 4, 1, axis=-1)).max(initial=0.0))


def true_peak_dbtp(x: np.ndarray, sr: int) -> float:
    return 20.0 * math.log10(true_peak(x, sr) + EPS)


def clipped_fraction(x: np.ndarray, *, rail: float = 0.999) -> float:
    """Fraction of samples at ``|x| >= rail`` that have a neighbour also at the rail (a flat top, not one peak)."""
    at = np.abs(np.atleast_2d(np.asarray(x, dtype=np.float64))) >= rail
    run = at & (np.roll(at, 1, axis=-1) | np.roll(at, -1, axis=-1))
    run[:, 0] &= at[:, 1]
    run[:, -1] &= at[:, -2]
    return float(run.mean())


def artifact_report(x: np.ndarray, sr: int) -> dict[str, float]:
    """All waveform metrics for a ``(C, N)`` or ``(N,)`` clip in [-1, 1]."""
    return {
        **click_metrics(x, sr),
        "pre_echo_db": pre_echo_db(x, sr),
        "noise_floor_dbfs": noise_floor_dbfs(x, sr),
        "dc_offset": dc_offset(x),
        "true_peak_dbtp": true_peak_dbtp(x, sr),
        "clipped_fraction": clipped_fraction(x),
    }
