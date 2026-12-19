"""Genesis wave 222: progress pct / bar."""

from __future__ import annotations

from utils.world.progress_pct import progress_bar, progress_pct


def test_progress():
    assert progress_pct(1, 4) == 25.0
    assert progress_pct(5, 4) == 100.0
    assert "#" in progress_bar(1, 2, width=10)
