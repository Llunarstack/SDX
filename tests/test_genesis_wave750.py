"""Genesis wave 750: pace_tokens."""

from __future__ import annotations

from utils.prompt.pace_tokens import pace_tokens


def test_pace_tokens():
    assert "fast" in pace_tokens(pace="fast")
