"""Genesis wave 736: shot_size_tokens."""

from __future__ import annotations

from utils.prompt.shot_size_tokens import shot_size_tokens


def test_shot_size_tokens():
    assert "close-up" in shot_size_tokens("cu")
