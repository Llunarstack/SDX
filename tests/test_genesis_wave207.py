"""Genesis wave 207: retry helper."""

from __future__ import annotations

from utils.world.retry import retry


def test_retry():
    state = {"n": 0}

    def flaky() -> str:
        state["n"] += 1
        if state["n"] < 3:
            raise RuntimeError("nope")
        return "ok"

    assert retry(flaky, attempts=3, delay_s=0) == "ok"
    try:
        retry(lambda: (_ for _ in ()).throw(ValueError("x")), attempts=2, delay_s=0)
        raise AssertionError("expected fail")
    except ValueError:
        pass
