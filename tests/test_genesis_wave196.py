"""Genesis wave 196: seed phrase."""

from __future__ import annotations

from utils.prompt.seed_phrase import seed_phrase


def test_seed_phrase():
    assert seed_phrase(42) == seed_phrase(42)
    assert seed_phrase(42) != seed_phrase(43)
    assert seed_phrase(1, words=4).count("-") == 3
