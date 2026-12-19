"""Genesis wave 211: ping-pong frames."""

from __future__ import annotations

from pipelines.video.ping_pong import ping_pong


def test_ping_pong():
    assert ping_pong([1, 2, 3, 4]) == [1, 2, 3, 4, 3, 2]
    assert ping_pong([1]) == [1]
