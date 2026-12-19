"""Genesis wave 42: skin soften, halation, capability matrix."""

from __future__ import annotations

from PIL import Image
from utils.generation.halation import halation
from utils.generation.skin_soften import skin_soften
from utils.world.capability_matrix import by_status, matrix


def test_skin_halation_matrix():
    img = Image.new("RGB", (32, 32), (160, 120, 100))
    img.paste((250, 250, 240), (8, 8, 16, 16))
    assert skin_soften(img).size == img.size
    assert halation(img).size == img.size
    m = matrix()
    assert m["capabilities"]
    assert by_status("Missing")
