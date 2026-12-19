"""Genesis wave 654: weather_grade_tokens."""

from __future__ import annotations

from utils.prompt.weather_grade_tokens import weather_grade_tokens


def test_weather_grade_tokens():
    s = weather_grade_tokens(weather="fog", grade="noir")
    assert "fog" in s and ("noir" in s or "monochrome" in s)
