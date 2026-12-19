"""Genesis wave 529: mood_tokens."""

from __future__ import annotations

from utils.prompt.mood_tokens import mood_tokens


def test_mood_tokens():
    assert "melancholy" in mood_tokens("melancholy")
