"""Genesis wave 64: chromatic aberration, budget guard."""

from __future__ import annotations

from PIL import Image
from utils.generation.chromatic_aberration import chromatic_aberration
from utils.world.budget_guard import estimate_cost


def test_ca_budget():
    img = Image.new("RGB", (48, 48), (100, 100, 100))
    img.paste((255, 0, 0), (10, 10, 30, 30))
    out = chromatic_aberration(img, amount=0.02)
    assert out.size == img.size
    e = estimate_cost(width=1024, height=1024, steps=50, batch=4)
    assert e.warn or e.relative_cost > 1
    assert estimate_cost(width=64, height=64, steps=10).relative_cost < 1
