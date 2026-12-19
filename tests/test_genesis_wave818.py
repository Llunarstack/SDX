"""Genesis wave 818: soft_clip, pairwise_diff/ratio, pulse, swap, darkness, hard_gate, p99, triangle."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.pairwise_diff import pairwise_diff
from pipelines.video.pairwise_ratio import pairwise_ratio
from utils.audio.hard_gate import hard_gate
from utils.audio.soft_clip import soft_clip
from utils.generation.darkness_luma import darkness_luma
from utils.generation.p99_luma import p99_luma
from utils.prompt.swap_tokens import swap_tokens
from utils.world.pulse import pulse
from utils.world.triangle import triangle


def test_wave818():
    clipped = soft_clip(np.array([10.0], dtype=np.float32), drive=1.0)
    assert abs(float(clipped[0]) - 1.0) < 1e-3
    assert pairwise_diff([1.0, 3.0, 6.0]) == [2.0, 3.0]
    assert pairwise_ratio([2.0, 4.0, 8.0]) == [2.0, 2.0]
    assert pulse(0, 1, 0.5) == 1.0 and pulse(0, 1, 2) == 0.0
    assert swap_tokens(["a", "b", "c"], 0, 2) == ["c", "b", "a"]
    img = Image.new("RGB", (2, 2), (0, 0, 0))
    assert abs(darkness_luma(img) - 1.0) < 1e-6
    gated = hard_gate(np.array([0.001, 0.5], dtype=np.float32), threshold=0.01)
    assert float(gated[0]) == 0.0 and abs(float(gated[1]) - 0.5) < 1e-6
    assert abs(p99_luma(Image.new("RGB", (2, 2), (10, 10, 10))) - 10.0) < 1e-6
    assert abs(triangle(0.25) - 0.5) < 1e-12
