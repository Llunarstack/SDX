"""Camera move prompt tokens."""

from __future__ import annotations

_MOVES = {
    "dolly-in": "slow dolly in toward subject",
    "dolly-out": "slow dolly out revealing environment",
    "orbit": "orbital camera move around subject",
    "crane-up": "crane up rising reveal",
    "handheld": "subtle handheld camera motion",
}


def camera_move_tokens(move: str = "dolly-in") -> str:
    return _MOVES.get(str(move).strip().lower(), str(move))
