"""Genesis wave 765: format_tokens."""

from __future__ import annotations

from utils.prompt.format_tokens import format_tokens


def test_format_tokens():
    assert "cinematic" in format_tokens("cinematic")
