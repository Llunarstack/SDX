"""Genesis wave 615: top_k."""

from __future__ import annotations

from utils.agentic.top_k import top_k


def test_top_k():
    assert top_k([0.1, 0.9, 0.5, 0.8], 2) == [1, 3]
