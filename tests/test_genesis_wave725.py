"""Genesis wave 725: same_size."""

from __future__ import annotations

from PIL import Image
from pipelines.video.same_size import same_size


def test_same_size():
    a = Image.new("RGB", (4, 4))
    b = Image.new("RGB", (4, 4))
    c = Image.new("RGB", (8, 4))
    assert same_size([a, b]) is True
    assert same_size([a, c]) is False
