"""Genesis wave 647: time_of_day_tokens."""

from __future__ import annotations

from utils.prompt.time_of_day_tokens import time_of_day_tokens


def test_time_of_day_tokens():
    assert "golden" in time_of_day_tokens("golden-hour")
