"""Artifact metrics: every synthetic defect must score worse than the clean clip it was made from."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from utils.audio import artifacts as A
from utils.modeling.audio_stft import STFTRepr

SR = 24000
T = np.arange(2 * SR) / SR


def _pluck(t0: float, f: float = 440.0) -> np.ndarray:
    tt = np.clip(T - t0, 0, None)
    return (T >= t0) * np.sin(2 * np.pi * f * tt) * np.minimum(tt / 0.002, 1) * np.exp(-6 * tt)


@pytest.fixture
def clean() -> np.ndarray:
    return 0.5 * (_pluck(0.3) + _pluck(1.1))


def test_clean_clip_scores_clean(clean):
    r = A.artifact_report(clean[None], SR)
    assert r["clicks_per_min"] == 0 and r["pre_echo_db"] < 0.5 and r["noise_floor_dbfs"] <= -100
    assert r["dc_offset"] < 1e-3 and r["clipped_fraction"] == 0 and r["true_peak_dbtp"] < -5
    assert list(np.round(A.detect_onsets(clean, SR) / SR, 2)) == [0.3, 1.1]


def test_clicks(clean):
    bad = clean.copy()
    bad[[5000, 20000, 33000]] += 0.4
    assert A.click_metrics(bad, SR)["clicks_per_min"] >= 150 > A.click_metrics(clean, SR)["clicks_per_min"]
    # Legitimate wideband content is not a click: white noise stays under the threshold.
    assert A.click_metrics(0.1 * np.random.default_rng(0).standard_normal(SR), SR)["clicks_per_min"] == 0


def test_pre_echo(clean):
    bad = clean.copy()
    for t0 in (0.3, 1.1):  # a -20 dB ramp leaking into the 30 ms before each onset
        i, n = int(t0 * SR), int(0.03 * SR)
        bad[i - n : i] += 0.05 * np.linspace(0, 1, n) * np.sin(2 * np.pi * 440 * T[i - n : i])
    assert A.pre_echo_db(bad, SR) > 15 > A.pre_echo_db(clean, SR) + 14
    # Steady background noise is not smear.
    hiss = clean + 0.003 * np.random.default_rng(0).standard_normal(T.size)
    assert A.pre_echo_db(hiss, SR) < 1.0


def test_noise_floor(clean):
    hiss = clean + 0.003 * np.random.default_rng(0).standard_normal(T.size)
    assert A.noise_floor_dbfs(hiss, SR) == pytest.approx(-50.5, abs=1.5)
    assert A.noise_floor_dbfs(clean, SR) == -120.0


def test_dc_offset_and_clipping(clean):
    assert A.dc_offset((clean + 0.02)[None]) == pytest.approx(0.02, abs=1e-4)
    clipped = np.clip(3 * clean, -1, 1)
    assert A.clipped_fraction(clipped) > 0.01 and A.clipped_fraction(clean) == 0
    assert A.true_peak_dbtp(clipped, SR) > -0.5 > A.true_peak_dbtp(clean, SR)


def test_true_peak_catches_intersample_overs():
    # A sine at fs/4 sampled at 45 degrees: every sample is 0.707 of the real peak.
    x = np.sin(2 * np.pi * (SR / 4) * np.arange(4800) / SR + np.pi / 4)
    assert np.abs(x).max() == pytest.approx(0.7071, abs=1e-3)
    assert A.true_peak(x, SR) == pytest.approx(1.0, abs=0.02)


def test_stft_inconsistency_and_projection(clean):
    rep = STFTRepr()
    y = rep.encode(torch.from_numpy(clean).float()[None, None])
    assert float(rep.inconsistency(y)) < 0.005  # a real signal's STFT is consistent
    spec = rep.to_spectrum(y)
    noise = 0.8 * torch.randn(spec.shape, generator=torch.Generator().manual_seed(0))
    bad = rep.from_spectrum(torch.polar(spec.abs(), spec.angle() + noise))  # phasey: right magnitude, wrong phase
    before = float(rep.inconsistency(bad))
    after = float(rep.inconsistency(rep.project(bad, 4)))
    assert before > 0.2 and after < 0.5 * before
    # The projection keeps the predicted magnitude.
    assert torch.allclose(rep.to_spectrum(rep.project(bad, 2)).abs(), spec.abs(), rtol=1e-4, atol=1e-6)
