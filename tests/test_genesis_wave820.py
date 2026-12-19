"""Genesis wave 820: midtone, envelope, running_min/sum, square, move, score_mean, highlight, rms_frames."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.running_min import running_min
from pipelines.video.running_sum import running_sum
from utils.agentic.score_mean import score_mean
from utils.audio.envelope_follower import envelope_follower
from utils.audio.rms_frames import rms_frames
from utils.generation.highlight_mean import highlight_mean
from utils.generation.midtone_luma import midtone_luma
from utils.prompt.move_token import move_token
from utils.world.square_wave import square_wave


def test_wave820():
    img = Image.new("RGB", (2, 2), (100, 100, 100))
    assert abs(midtone_luma(img) - 100.0) < 1e-6
    env = envelope_follower(np.array([0.0, 1.0, 0.0], dtype=np.float32), attack=1.0, release=1.0)
    assert env.shape == (3,)
    assert running_min([3.0, 1.0, 2.0]) == [3.0, 1.0, 1.0]
    assert running_sum([1.0, 2.0, 3.0]) == [1.0, 3.0, 6.0]
    assert square_wave(0.25) == 1.0 and square_wave(0.75) == -1.0
    assert move_token(["a", "b", "c"], 0, 2) == ["b", "c", "a"]
    assert abs(score_mean([1.0, 3.0]) - 2.0) < 1e-12
    bright = Image.new("RGB", (2, 2), (220, 220, 220))
    assert abs(highlight_mean(bright, threshold=200) - 220.0) < 1e-6
    rms = rms_frames(np.ones(4, dtype=np.float32), frame=2)
    assert rms.shape == (2,) and abs(float(rms[0]) - 1.0) < 1e-6
