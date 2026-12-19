"""Genesis wave 100: milestone smoke — look list + idea index still healthy."""

from __future__ import annotations

from PIL import Image
from utils.generation.look_stack import list_looks
from utils.generation.pad_to_square import pad_to_square
from utils.world.idea_index import index_report


def test_wave100_milestone():
    assert len(list_looks()) >= 8
    assert index_report()["count"] >= 50
    assert pad_to_square(Image.new("RGB", (10, 20), (0, 0, 0))).size == (20, 20)
