"""Genesis wave 541: film_stock_tokens."""

from __future__ import annotations

from utils.prompt.film_stock_tokens import film_stock_tokens


def test_film_stock_tokens():
    assert "Portra" in film_stock_tokens("portra") or "portra" in film_stock_tokens("portra").lower()
