"""Genesis wave 204: slugify."""

from __future__ import annotations

from utils.world.slugify import slugify


def test_slugify():
    assert slugify("Hello World!") == "hello-world"
    assert slugify("@@@") == "untitled"
    assert len(slugify("a" * 100, max_len=16)) == 16
