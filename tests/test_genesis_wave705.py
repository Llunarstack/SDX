"""Genesis wave 705: artist_tokens."""

from __future__ import annotations

from utils.prompt.artist_tokens import artist_tokens


def test_artist_tokens():
    assert "concept" in artist_tokens("concept-art")
