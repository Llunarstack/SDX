"""Composition / framing prompt tokens."""

from __future__ import annotations

_COMP = {
    "rule-of-thirds": "rule of thirds composition, balanced negative space",
    "centered": "centered subject, symmetrical framing",
    "leading-lines": "leading lines drawing the eye to the subject",
    "dutch": "dutch angle, tilted horizon, dynamic tension",
    "close-up": "tight close-up framing, intimate detail",
}


def composition_tokens(kind: str = "rule-of-thirds") -> str:
    return _COMP.get(str(kind).strip().lower(), str(kind))
