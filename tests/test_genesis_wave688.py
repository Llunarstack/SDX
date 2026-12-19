"""Genesis wave 688: is_empty."""

from __future__ import annotations

from pipelines.video.is_empty import is_empty


def test_is_empty():
    assert is_empty([]) is True
    assert is_empty([1]) is False
