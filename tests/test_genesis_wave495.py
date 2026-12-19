"""Genesis wave 495: pass_fail."""

from __future__ import annotations

from utils.agentic.pass_fail import pass_fail


def test_pass_fail():
    assert pass_fail(0.8, threshold=0.7) is True
    assert pass_fail(0.5, threshold=0.7) is False
