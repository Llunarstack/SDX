"""Genesis wave 777: ones / middle / compose / keyword_boost."""

from __future__ import annotations

from pipelines.video.middle import middle
from utils.audio.ones import ones
from utils.prompt.keyword_boost import keyword_boost
from utils.world.compose import compose


def test_wave777():
    assert ones(3).tolist() == [1.0, 1.0, 1.0]
    assert middle([10, 20, 30]) == 20
    assert compose(lambda x: x + 1, lambda x: x * 2)(3) == 7
    assert keyword_boost("sharp", times=2) == "sharp, sharp"
