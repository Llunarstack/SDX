"""Genesis wave 829: luma_zscore, crossfade, abs_frames, mish, token_set, score_median."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.abs_frames import abs_frames
from utils.agentic.score_median import score_median
from utils.audio.crossfade_mono import crossfade_mono
from utils.generation.luma_zscore import luma_zscore
from utils.prompt.token_set import token_set
from utils.world.mish import mish


def test_wave829():
    img = Image.new("RGB", (2, 2), (100, 100, 100))
    z = luma_zscore(img)
    assert z.shape == (2, 2)
    assert abs(float(np.mean(z))) < 1e-5
    xf = crossfade_mono(np.ones(4, dtype=np.float32), np.zeros(4, dtype=np.float32), fade=2)
    assert xf.size == 6
    assert abs_frames([-2.0, 3.0]) == [2.0, 3.0]
    assert abs(mish(0.0)) < 1e-12
    assert token_set(["a", "b", "a"]) == {"a", "b"}
    assert abs(score_median([1.0, 3.0, 2.0]) - 2.0) < 1e-12
