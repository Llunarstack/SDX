"""Genesis wave 691: negative_tokens."""

from __future__ import annotations

from utils.prompt.negative_tokens import negative_tokens


def test_negative_tokens():
    assert "blurry" in negative_tokens("quality")
