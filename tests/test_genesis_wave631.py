"""Genesis wave 631: composition_tokens."""

from __future__ import annotations

from utils.prompt.composition_tokens import composition_tokens


def test_composition_tokens():
    assert "thirds" in composition_tokens("rule-of-thirds")
