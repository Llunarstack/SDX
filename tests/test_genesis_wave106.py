"""Genesis wave 106: stopwatch."""

from __future__ import annotations

import time

from utils.world.stopwatch import Stopwatch


def test_stopwatch():
    sw = Stopwatch()
    time.sleep(0.01)
    dt = sw.lap()
    assert dt >= 0.0
    assert sw.total() >= dt
