"""Genesis wave 834: channel_max, repeat_n, pow, cosine, issuperset, score_entropy."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.pow_frames import pow_frames
from utils.agentic.score_entropy import score_entropy
from utils.audio.repeat_signal_n import repeat_signal_n
from utils.generation.channel_max import channel_max
from utils.prompt.tokens_issuperset import tokens_issuperset
from utils.world.cosine_sim import cosine_sim


def test_wave834():
    img = Image.new("RGB", (1, 1), (10, 200, 50))
    assert channel_max(img).getpixel((0, 0)) == 200
    rep = repeat_signal_n(np.array([1.0, 2.0], dtype=np.float32), 2)
    assert rep.tolist() == [1.0, 2.0, 1.0, 2.0]
    assert pow_frames([2.0, 3.0], 2) == [4.0, 9.0]
    assert abs(cosine_sim(1, 0, 1, 0) - 1.0) < 1e-12
    assert abs(cosine_sim(1, 0, 0, 1)) < 1e-12
    assert tokens_issuperset(["a", "b", "c"], ["a", "b"])
    assert abs(score_entropy([0.0, 0.0]) - 1.0) < 1e-12
