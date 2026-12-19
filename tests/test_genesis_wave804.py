"""Genesis wave 804: take_while / drop_while / title_tokens / bands_of."""

from __future__ import annotations

from PIL import Image
from pipelines.video.drop_while import drop_while
from pipelines.video.take_while import take_while
from utils.generation.bands_of import bands_of
from utils.prompt.title_tokens import title_tokens


def test_wave804():
    assert take_while([1, 2, 3, 0], lambda x: x > 0) == [1, 2, 3]
    assert drop_while([0, 0, 1, 2], lambda x: x == 0) == [1, 2]
    assert title_tokens(["soft light"]) == ["Soft Light"]
    assert bands_of(Image.new("RGB", (1, 1))) == ("R", "G", "B")
