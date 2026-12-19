"""Genesis wave 35: mirror pad, checksums, layer manifest."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from utils.generation.checksum_image import image_sha256
from utils.generation.mirror_pad import mirror_pad
from utils.world.layer_manifest import build_manifest, save_manifest
from utils.world.schema import Layer, LayerStack


def test_pad_checksum_manifest(tmp_path: Path):
    img = Image.new("RGB", (20, 10), (10, 20, 30))
    padded = mirror_pad(img, left=4, right=4, top=2, bottom=2)
    assert padded.size == (28, 14)
    h1 = image_sha256(img)
    h2 = image_sha256(img.copy())
    assert h1 == h2
    stack = LayerStack(width=20, height=10, layers=[Layer(id="a", name="a")])
    man = build_manifest(stack, {"a": img})
    assert man.layers[0]["sha256"] == h1
    save_manifest(man, tmp_path / "m.json")
