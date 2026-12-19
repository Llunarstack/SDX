"""Predicate that always returns False."""

from __future__ import annotations


def never(*_args, **_kwargs) -> bool:
    return False
