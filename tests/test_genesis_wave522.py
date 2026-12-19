"""Genesis wave 522: lighting_tokens."""

from __future__ import annotations

from utils.prompt.lighting_tokens import lighting_tokens


def test_lighting_tokens():
    assert "noir" in lighting_tokens("noir").lower() or "shadow" in lighting_tokens("noir")
