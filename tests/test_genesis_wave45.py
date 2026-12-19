"""Genesis wave 45: stipple, prompt budget."""

from __future__ import annotations

from PIL import Image
from utils.generation.voronoi_stipple import stipple
from utils.world.prompt_budget import approx_tokens, enforce_budget


def test_stipple_budget():
    img = Image.new("RGB", (64, 48), (200, 200, 200))
    img.paste((20, 20, 20), (10, 10, 40, 40))
    dots = stipple(img, n_points=50, seed=1)
    assert dots.size == img.size
    b = enforce_budget("one two three " * 40, limit_chars=50)
    assert not b.ok and len(b.truncated) <= 50
    assert approx_tokens("a b c d e") == 5
