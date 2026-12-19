"""Genesis wave 30: parallax, grain, prompt graph."""

from __future__ import annotations

from PIL import Image
from utils.generation.grain import add_grain
from utils.generation.parallax import parallax_shift
from utils.world.prompt_graph import parse_prompt_graph


def test_parallax_grain_prompt_graph():
    img = Image.new("RGB", (48, 48), (80, 80, 90))
    img.paste((200, 100, 80), (8, 8, 24, 24))
    depth = Image.new("L", (48, 48), 40)
    depth.paste(220, (8, 8, 24, 24))
    shifted = parallax_shift(img, depth, dx=6)
    assert shifted.size == img.size
    grainy = add_grain(img, amount=0.05, seed=1)
    assert grainy.size == img.size
    pg = parse_prompt_graph("a red cat on a blue mat, soft light")
    assert len(pg.graph.nodes) >= 2
    assert pg.tokens
