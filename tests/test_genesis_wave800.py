"""Genesis wave 800 milestone: inventory sanity."""

from __future__ import annotations

from pathlib import Path


def test_wave800_count():
    n = sum(1 for _ in Path("tests").glob("test_genesis*.py"))
    assert n >= 800
