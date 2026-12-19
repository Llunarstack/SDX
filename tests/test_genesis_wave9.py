"""Genesis wave 9: environment edits + infinite canvas expand."""

from __future__ import annotations

from PIL import Image
from utils.generation.infinite_canvas import expand
from utils.world.environment import EnvironmentEdit, apply_aging, apply_season


def test_environment_patches():
    e = EnvironmentEdit(season="winter", weather="light snow")
    assert "winter" in e.prompt_patch()
    assert "winter" in apply_season("a cabin", "winter")
    assert "weathered" in apply_aging("a door", 40)


def test_infinite_canvas_expand():
    img = Image.new("RGB", (20, 10), (12, 34, 56))
    out = expand(img, left=5, right=5, top=2, bottom=2, mode="edge")
    assert out.size == (30, 14)
    mir = expand(img, left=4, mode="mirror")
    assert mir.size == (24, 10)
