"""Genesis wave 742: zip_map."""

from __future__ import annotations

from pipelines.video.zip_map import zip_map


def test_zip_map():
    assert zip_map([1, 2], [10, 20], lambda a, b: a + b) == [11, 22]
