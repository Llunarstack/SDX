"""Film stock prompt token presets."""

from __future__ import annotations

_STOCKS = {
    "portra": "Kodak Portra-like soft skin tones, fine grain",
    "velvia": "Velvia-like saturated landscapes, deep greens",
    "trix": "Tri-X black and white grain, punchy contrast",
    "ektar": "Ektar-like vivid color, clean reds",
    "cinestill": "CineStill-like halation, night tungsten glow",
}


def film_stock_tokens(stock: str = "portra") -> str:
    return _STOCKS.get(str(stock).strip().lower(), str(stock))
