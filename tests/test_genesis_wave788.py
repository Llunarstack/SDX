"""Genesis wave 788: not_pred / comma_join / exact_size."""

from __future__ import annotations

from PIL import Image
from utils.generation.exact_size import exact_size
from utils.prompt.comma_join import comma_join
from utils.world.not_pred import not_pred


def test_wave788():
    assert not_pred(lambda x: x > 0)(-1) is True
    assert comma_join(["a", "b"]) == "a, b"
    assert exact_size(Image.new("RGB", (4, 5)), (4, 5)) is True
