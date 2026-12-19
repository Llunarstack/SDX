"""Genesis wave 841: swap_channels, pinkish, sort_desc, perp2, digit token, cumsum."""

from __future__ import annotations

from PIL import Image
from pipelines.video.sort_desc_frames import sort_desc_frames
from utils.agentic.score_cumsum import score_cumsum
from utils.audio.noise_pinkish import noise_pinkish
from utils.generation.swap_channels import swap_channels
from utils.prompt.has_digit_token import has_digit_token
from utils.world.perp2 import perp2


def test_wave841():
    img = Image.new("RGB", (1, 1), (10, 20, 30))
    assert swap_channels(img, 0, 2).getpixel((0, 0)) == (30, 20, 10)
    pink = noise_pinkish(32, amp=0.8, seed=1)
    assert pink.shape == (32,)
    assert sort_desc_frames([1.0, 3.0, 2.0]) == [3.0, 2.0, 1.0]
    assert perp2(1, 0) == (0.0, 1.0)
    assert has_digit_token(["v2", "hero"])
    assert not has_digit_token(["hero", "shot"])
    assert score_cumsum([1.0, 2.0, 3.0]) == [1.0, 3.0, 6.0]
