"""Genesis wave 458: score_rubric."""

from __future__ import annotations

from utils.agentic.score_rubric import score_rubric


def test_score_rubric():
    assert abs(score_rubric({"a": 1.0, "b": 0.0}, {"a": 1.0, "b": 1.0}) - 0.5) < 1e-9
