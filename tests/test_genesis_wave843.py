"""Genesis wave 843: grayscale_rgb, click, percentile, dist2, filter_min_len, score_diff."""

from __future__ import annotations

from PIL import Image
from pipelines.video.percentile_frames import percentile_frames
from utils.agentic.score_diff import score_diff
from utils.audio.click_impulse import click_impulse
from utils.generation.grayscale_rgb import grayscale_rgb
from utils.prompt.filter_min_len import filter_min_len
from utils.world.dist2 import dist2


def test_wave843():
    img = Image.new("RGB", (1, 1), (0, 90, 180))
    g = grayscale_rgb(img)
    assert g.mode == "RGB" and g.getpixel((0, 0))[0] == g.getpixel((0, 0))[1]
    click = click_impulse(5, index=2, amp=0.75)
    assert float(click[2]) == 0.75 and float(click[0]) == 0.0
    assert abs(percentile_frames([1.0, 2.0, 3.0, 4.0, 5.0], 50) - 3.0) < 1e-12
    assert abs(dist2(0, 0, 3, 4) - 5.0) < 1e-12
    assert filter_min_len(["a", "bb", "ccc"], 2) == ["bb", "ccc"]
    assert score_diff([1.0, 3.0, 6.0]) == [2.0, 3.0]
