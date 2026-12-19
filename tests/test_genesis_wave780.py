"""Genesis wave 780: pipeline / exclude_tokens."""

from __future__ import annotations

from utils.prompt.exclude_tokens import exclude_tokens
from utils.world.pipeline import pipeline


def test_wave780():
    assert pipeline(2, [lambda x: x + 1, lambda x: x * 3]) == 9
    assert exclude_tokens(["blur", "text"]) == "no blur, no text"
