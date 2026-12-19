"""Genesis wave 769: find_first / coalesce2 / medium_tokens."""

from __future__ import annotations

from pipelines.video.find_first import find_first
from utils.prompt.medium_tokens import medium_tokens
from utils.world.coalesce2 import coalesce2


def test_find_coalesce_medium():
    assert find_first([1, 2, 3], lambda x: x > 1) == 2
    assert coalesce2(None, 5) == 5
    assert "watercolor" in medium_tokens("watercolor")
