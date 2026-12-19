"""Time-of-day lighting prompt tokens."""

from __future__ import annotations

_TOD = {
    "dawn": "dawn light, cool blue-pink sky, soft low sun",
    "noon": "harsh noon sunlight, short shadows, bright overhead",
    "golden-hour": "golden hour, warm low sun, long shadows",
    "dusk": "dusk afterglow, blue hour transition",
    "night": "nighttime, moonlit ambience, practical lights",
}


def time_of_day_tokens(when: str = "golden-hour") -> str:
    return _TOD.get(str(when).strip().lower(), str(when))
