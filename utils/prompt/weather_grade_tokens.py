"""Combine weather + grade token strings."""

from __future__ import annotations

from utils.prompt.color_grade_tokens import color_grade_tokens
from utils.prompt.weather_tokens import weather_tokens


def weather_grade_tokens(*, weather: str = "clear", grade: str = "teal-orange") -> str:
    return f"{weather_tokens(weather)}, {color_grade_tokens(grade)}"
