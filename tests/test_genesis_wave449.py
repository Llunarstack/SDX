"""Genesis wave 449: drop_every."""

from __future__ import annotations

from pipelines.video.drop_every import drop_every


def test_drop_every():
    assert drop_every([1, 2, 3, 4, 5, 6], 3) == [1, 2, 4, 5]
