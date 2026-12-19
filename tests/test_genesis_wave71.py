"""Genesis wave 71: frosted glass, tag index."""

from __future__ import annotations

from PIL import Image
from utils.generation.frosted_glass import frosted_glass
from utils.world.tag_index import TagIndex


def test_frost_tags():
    img = Image.new("RGB", (24, 24), (120, 100, 80))
    assert frosted_glass(img, radius=2).size == img.size
    idx = TagIndex()
    idx.add("a", ["warm", "interior"])
    idx.add("b", ["warm", "exterior"])
    assert idx.query_all(["warm", "interior"]) == ["a"]
    assert set(idx.query_any(["interior", "exterior"])) == {"a", "b"}
