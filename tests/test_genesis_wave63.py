"""Genesis wave 63: thermal, night vision looks."""

from __future__ import annotations

from PIL import Image
from utils.generation.look_stack import apply_look
from utils.generation.night_vision import night_vision
from utils.generation.thermal import thermal


def test_thermal_nvg():
    img = Image.new("RGB", (24, 24), (80, 80, 80))
    img.paste((200, 200, 200), (8, 8, 16, 16))
    assert thermal(img).size == img.size
    assert night_vision(img).size == img.size
    assert apply_look(img, "thermal").size == img.size
    assert apply_look(img, "nvg").size == img.size
