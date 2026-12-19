"""Genesis wave 86: bytes fmt."""

from __future__ import annotations

from utils.world.bytes_fmt import format_bytes


def test_format_bytes():
    assert format_bytes(500) == "500 B"
    assert "KB" in format_bytes(2048)
    assert "MB" in format_bytes(5 * 1024 * 1024)
