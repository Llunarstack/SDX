"""Genesis wave 550: weather_tokens."""

from __future__ import annotations

from utils.prompt.weather_tokens import weather_tokens


def test_weather_tokens():
    assert "fog" in weather_tokens("fog")
