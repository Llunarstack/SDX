"""Genesis wave 150: layer content hash."""

from __future__ import annotations

from PIL import Image
from utils.world.layer_hash import hash_image, hash_layers


def test_hash_image_stable():
    a = Image.new("RGBA", (8, 8), (1, 2, 3, 255))
    b = Image.new("RGBA", (8, 8), (1, 2, 3, 255))
    c = Image.new("RGBA", (8, 8), (9, 2, 3, 255))
    assert hash_image(a) == hash_image(b)
    assert hash_image(a) != hash_image(c)
    layers = [{"name": "a", "image": a}, {"name": "c", "image": c}]
    h = hash_layers(layers)
    assert set(h) == {"a", "c"} and h["a"] != h["c"]
