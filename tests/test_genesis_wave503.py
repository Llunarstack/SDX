"""Genesis wave 503: aspect_tokens."""

from __future__ import annotations

from utils.prompt.aspect_tokens import aspect_tokens


def test_aspect_tokens():
    assert "widescreen" in aspect_tokens("16:9")
    assert "aspect ratio" in aspect_tokens("7:5")
