"""Genesis wave 83: retry helper."""

from __future__ import annotations

from utils.world.retry import retry


def test_retry():
    state = {"n": 0}

    def flaky():
        state["n"] += 1
        if state["n"] < 3:
            raise RuntimeError("nope")
        return "ok"

    assert retry(flaky, attempts=5, delay_s=0) == "ok"
    assert state["n"] == 3
