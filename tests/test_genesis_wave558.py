"""Genesis wave 558: era_tokens."""

from __future__ import annotations

from utils.prompt.era_tokens import era_tokens


def test_era_tokens():
    assert "1980" in era_tokens("1980s") or "neon" in era_tokens("1980s")
