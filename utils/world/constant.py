"""Return a constant-producing callable."""

from __future__ import annotations

from typing import TypeVar

T = TypeVar("T")


def constant(value: T):
    def _fn(*_args, **_kwargs) -> T:
        return value

    return _fn
