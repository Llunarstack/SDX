"""Genesis wave 238: human_bytes."""

from __future__ import annotations

from utils.world.human_bytes import human_bytes


def test_human_bytes():
    assert human_bytes(500) == "500 B"
    assert "KiB" in human_bytes(2048)
