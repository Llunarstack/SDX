"""Genesis wave 828: offset, gelu, flatten, topk_mean."""

from __future__ import annotations

from pipelines.video.offset_frames import offset_frames
from utils.agentic.score_topk_mean import score_topk_mean
from utils.prompt.flatten_tokens import flatten_tokens
from utils.world.gelu import gelu


def test_wave828():
    assert offset_frames([1.0, 2.0], -0.5) == [0.5, 1.5]
    assert gelu(0.0) == 0.0
    assert flatten_tokens(["a"], ["b", "c"]) == ["a", "b", "c"]
    assert abs(score_topk_mean([1.0, 5.0, 3.0, 2.0], 2) - 4.0) < 1e-12
