"""Genesis wave 682: join_tokens."""

from __future__ import annotations

from utils.prompt.join_tokens import join_tokens


def test_join_tokens():
    assert join_tokens("a", ["b", "c"]) == "a, b, c"
