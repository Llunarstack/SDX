"""Decibel to linear amplitude (and reverse)."""

from __future__ import annotations

import math


def db_to_lin(db: float) -> float:
    return math.pow(10.0, float(db) / 20.0)


def lin_to_db(lin: float, *, eps: float = 1e-12) -> float:
    return 20.0 * math.log10(max(eps, float(lin)))
