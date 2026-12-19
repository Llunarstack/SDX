"""Genesis wave 235: parse_bool."""

from __future__ import annotations

from utils.world.parse_bool import parse_bool


def test_parse_bool():
    assert parse_bool("YES") is True
    assert parse_bool("off") is False
    assert parse_bool(None, default=True) is True
