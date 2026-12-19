"""Generation metrics in ``pipelines.video.quality``: a synthetic bad clip must score worse than a clean one."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from pipelines.video.quality import i2v_drift, temporal_flicker, temporal_seam_ratio


def _moving_square(frames: int = 12, size: int = 32) -> np.ndarray:
    """Clean clip ``(T, H, W, 3)``: a bright square slides 1 px per frame over a flat grey background."""
    clip = np.full((frames, size, size, 3), 0.3, dtype=np.float32)
    for t in range(frames):
        clip[t, 10:18, 4 + t : 12 + t] = 0.9
    return clip


def test_flicker_ignores_motion_and_catches_background_pulsing():
    clean = _moving_square()
    bad = clean.copy()
    bad += np.random.default_rng(0).uniform(-0.05, 0.05, (len(bad), 1, 1, 1)).astype(np.float32)  # global pulsing
    score_clean, score_bad = temporal_flicker(clean), temporal_flicker(bad)
    assert score_clean < 1e-6  # the moving square is excluded, the flat background is still
    assert score_bad > 0.02
    assert temporal_flicker(torch.from_numpy(bad)) == pytest.approx(score_bad)  # tensors work too
    assert temporal_flicker(clean[:2]) == 0.0


def test_i2v_drift_rises_when_colour_and_identity_creep():
    clean = _moving_square()[:1].repeat(12, axis=0)  # the I2V ideal: the subject holds still
    clean += np.random.default_rng(1).normal(0, 0.01, clean.shape).astype(np.float32)
    bad = clean.copy()
    for t in range(len(bad)):
        bad[t, ..., 0] += 0.04 * t  # red creeps in
        bad[t] = np.roll(bad[t], t, axis=1)  # the subject slides away from the anchor
    drift_clean, drift_bad = i2v_drift(clean), i2v_drift(bad)
    assert drift_clean.shape == (12,) and drift_bad[0] == pytest.approx(0.0, abs=1e-6)
    assert drift_clean.max() < 0.05
    assert drift_bad[-1] > 5 * drift_clean.max() and np.all(np.diff(drift_bad[1:]) > 0)
    # An explicit anchor equal to frame 0 gives the same curve.
    np.testing.assert_allclose(i2v_drift(bad, anchor=bad[0]), drift_bad, atol=1e-6)


def test_seam_ratio_flags_chunk_boundary_jumps():
    clean = _moving_square(frames=16)
    bad = clean.copy()
    for k, start in enumerate(range(0, 16, 4)):
        bad[start : start + 4] += 0.08 * (k % 2)  # every other 4-frame chunk is brighter
    ratio_clean, ratio_bad = temporal_seam_ratio(clean, 4), temporal_seam_ratio(bad, 4)
    assert ratio_clean == pytest.approx(1.0, abs=0.05)
    assert ratio_bad > 3.0
    assert temporal_seam_ratio(clean, 16) == 1.0  # one chunk: no boundary
    with pytest.raises(ValueError):
        temporal_seam_ratio(clean, 0)
