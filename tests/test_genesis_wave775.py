"""Genesis wave 775: megapixels / zeros / head / tail."""

from __future__ import annotations

from PIL import Image
from pipelines.video.head import head
from pipelines.video.tail import tail
from utils.audio.zeros import zeros
from utils.generation.megapixels import megapixels


def test_wave775():
    assert abs(megapixels(Image.new("RGB", (1000, 1000))) - 1.0) < 1e-9
    assert zeros(4).tolist() == [0.0, 0.0, 0.0, 0.0]
    assert head([1, 2, 3, 4], 2) == [1, 2]
    assert tail([1, 2, 3, 4], 2) == [3, 4]
