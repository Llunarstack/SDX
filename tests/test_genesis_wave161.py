"""Genesis wave 161: prompt budget."""

from __future__ import annotations

from utils.world.prompt_budget import approx_tokens, enforce_budget


def test_prompt_budget():
    assert approx_tokens("one two three") == 3
    report = enforce_budget("x" * 20, limit_chars=10)
    assert not report.ok and report.truncated.endswith("…")
    assert enforce_budget("short", limit_chars=100).ok
