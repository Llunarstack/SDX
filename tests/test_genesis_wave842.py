"""Genesis wave 842: invert_rgb, brownish, rank, lerp2, upper token, cumprod."""

from __future__ import annotations

from PIL import Image
from pipelines.video.rank_frames import rank_frames
from utils.agentic.score_cumprod import score_cumprod
from utils.audio.noise_brownish import noise_brownish
from utils.generation.invert_rgb import invert_rgb
from utils.prompt.has_upper_token import has_upper_token
from utils.world.lerp2 import lerp2


def test_wave842():
    img = Image.new("RGB", (1, 1), (0, 100, 255))
    assert invert_rgb(img).getpixel((0, 0)) == (255, 155, 0)
    brown = noise_brownish(24, amp=0.5, seed=2)
    assert brown.shape == (24,)
    assert rank_frames([30.0, 10.0, 20.0]) == [2, 0, 1]
    assert lerp2(0, 0, 10, 20, 0.5) == (5.0, 10.0)
    assert has_upper_token(["Hero", "shot"])
    assert not has_upper_token(["hero", "shot"])
    assert score_cumprod([2.0, 3.0, 4.0]) == [2.0, 6.0, 24.0]
