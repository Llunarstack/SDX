"""Genesis wave 744: transition_tokens."""

from __future__ import annotations

from utils.prompt.transition_tokens import transition_tokens


def test_transition_tokens():
    assert "dissolve" in transition_tokens("dissolve")
