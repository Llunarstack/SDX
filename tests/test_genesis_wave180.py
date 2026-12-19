"""Genesis wave 180: Lab / deltaE."""

from __future__ import annotations

from PIL import Image
from utils.generation.lab_convert import delta_e76, rgb_to_lab


def test_lab_delta():
    a = Image.new("RGB", (8, 8), (255, 0, 0))
    b = Image.new("RGB", (8, 8), (0, 0, 255))
    lab = rgb_to_lab(a)
    assert lab.shape == (8, 8, 3)
    assert delta_e76(a, a) < 1e-3
    assert delta_e76(a, b) > 50
