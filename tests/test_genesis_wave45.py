"""Genesis wave 45: stipple, prompt budget."""

from __future__ import annotations

from PIL import Image
from utils.generation.voronoi_stipple import stipple
from utils.world.prompt_budget import measure_prompt, truncate_words


def test_stipple_budget():
    img = Image.new("RGB", (64, 48), (200, 200, 200))
    img.paste((20, 20, 20), (10, 10, 40, 40))
    dots = stipple(img, n_points=50, seed=1)
    assert dots.size == img.size
    b = measure_prompt("one two three " * 40, token_limit=50)
    assert b.over_budget
    assert len(truncate_words("a b c d e", max_words=3).split()) == 3
