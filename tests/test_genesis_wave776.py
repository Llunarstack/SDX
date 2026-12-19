"""Genesis wave 776: tap / moodboard / bytes_estimate."""

from __future__ import annotations

from PIL import Image
from utils.generation.bytes_estimate import bytes_estimate
from utils.prompt.moodboard_tokens import moodboard_tokens
from utils.world.tap import tap


def test_wave776():
    box: list[int] = []
    assert tap(5, box.append) == 5 and box == [5]
    assert moodboard_tokens(["neon", "rain", ""]) == "neon, rain"
    assert bytes_estimate(Image.new("RGB", (10, 10))) == 300
