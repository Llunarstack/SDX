"""Genesis wave 169: negative merge."""

from __future__ import annotations

from utils.prompt.negative_merge import merge_negatives


def test_merge_negatives():
    out = merge_negatives("blurry, lowres", "lowres, watermark", " Blurry ")
    assert out == "blurry, lowres, watermark"
    assert merge_negatives("a, b, c", limit=2) == "a, b"
