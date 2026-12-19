"""Genesis wave 37: channel ops, dependency DOT."""

from __future__ import annotations

from PIL import Image
from utils.generation.channel_ops import extract_channel, mix_channels, swap_channels
from utils.world.dependency_dot import layer_deps_dot
from utils.world.schema import Layer, LayerStack


def test_channels_and_dot():
    img = Image.new("RGB", (8, 8), (255, 0, 0))
    assert extract_channel(img, "r").getpixel((0, 0)) == (255, 255, 255)
    assert swap_channels(img, "bgr").getpixel((0, 0))[2] == 255
    mixed = mix_channels(img, matrix=((0.5, 0.5, 0), (0, 1, 0), (0, 0, 1)))
    assert mixed.size == img.size
    stack = LayerStack(
        width=8,
        height=8,
        layers=[
            Layer(id="a", name="a", z_index=0),
            Layer(id="b", name="b", z_index=1, deps=["a"]),
        ],
    )
    dot = layer_deps_dot(stack)
    assert '"b" -> "a"' in dot
