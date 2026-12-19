"""Genesis wave 616: atmosphere_tokens."""

from __future__ import annotations

from utils.prompt.atmosphere_tokens import atmosphere_tokens


def test_atmosphere_tokens():
    assert "haze" in atmosphere_tokens()
