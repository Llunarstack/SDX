"""Genesis wave 623: color_grade_tokens."""

from __future__ import annotations

from utils.prompt.color_grade_tokens import color_grade_tokens


def test_color_grade_tokens():
    assert "teal" in color_grade_tokens("teal-orange")
