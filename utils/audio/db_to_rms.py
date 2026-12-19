"""Convert dBFS to RMS amplitude (ref=1.0)."""

from __future__ import annotations


def db_to_rms(db: float) -> float:
    return 10.0 ** (float(db) / 20.0)
