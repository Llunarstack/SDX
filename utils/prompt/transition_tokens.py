"""Edit transition prompt tokens."""

from __future__ import annotations

_TRANS = {
    "cut": "hard cut transition",
    "dissolve": "soft dissolve crossfade",
    "wipe": "directional wipe transition",
    "match-cut": "match cut on form/motion",
    "smash": "smash cut for contrast",
}


def transition_tokens(kind: str = "cut") -> str:
    return _TRANS.get(str(kind).strip().lower(), str(kind))
