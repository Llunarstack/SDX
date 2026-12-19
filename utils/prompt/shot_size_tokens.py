"""Shot size / framing distance tokens."""

from __future__ import annotations

_SHOTS = {
    "ecu": "extreme close-up, isolating a detail",
    "cu": "close-up shot, face fills frame",
    "ms": "medium shot, waist-up framing",
    "ws": "wide shot, full body in environment",
    "ews": "extreme wide shot, vast establishing view",
}


def shot_size_tokens(size: str = "ms") -> str:
    return _SHOTS.get(str(size).strip().lower(), str(size))
