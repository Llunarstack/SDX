"""Genesis wave 827: luma_mad/energy, sidechain, scale, swish, tokens_equal, weighted_mean, mix."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.scale_frames import scale_frames
from utils.agentic.score_weighted_mean import score_weighted_mean
from utils.audio.mix_mono import mix_mono
from utils.audio.sidechain_duck import sidechain_duck
from utils.generation.luma_energy import luma_energy
from utils.generation.luma_mad import luma_mad
from utils.prompt.tokens_equal import tokens_equal
from utils.world.swish import swish


def test_wave827():
    flat = Image.new("RGB", (2, 2), (30, 30, 30))
    assert abs(luma_mad(flat)) < 1e-6
    assert luma_energy(flat) > 0.0
    ducked = sidechain_duck(
        np.ones(4, dtype=np.float32),
        np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float32),
        amount=1.0,
        attack=1.0,
        release=1.0,
    )
    assert ducked.shape == (4,)
    assert scale_frames([1.0, 2.0], 2.0) == [2.0, 4.0]
    assert abs(swish(0.0)) < 1e-12
    assert tokens_equal(["a", "b"], [" a ", "b"])
    assert abs(score_weighted_mean([1.0, 3.0], [1.0, 1.0]) - 2.0) < 1e-12
    mixed = mix_mono(np.ones(3, dtype=np.float32), np.ones(3, dtype=np.float32), 0.5, 0.5)
    assert abs(float(mixed[0]) - 1.0) < 1e-6
