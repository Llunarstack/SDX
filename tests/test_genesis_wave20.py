"""Genesis wave 20: DNA bundle, layer diff, object registry."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from utils.generation.layer_diff import abs_diff, change_mask, change_ratio
from utils.prompt.dna_bundle import extract_bundle, save_bundle
from utils.world.object_registry import ObjectRegistry, save_registry


def test_dna_bundle_diff_registry(tmp_path: Path):
    img = Image.new("RGB", (48, 48), (100, 80, 60))
    bundle = extract_bundle(img, prompt="warm serene interior")
    assert bundle.film is not None and bundle.emotion is not None
    save_bundle(bundle, tmp_path / "b.sdxdna")

    a = Image.new("RGB", (32, 32), (0, 0, 0))
    b = Image.new("RGB", (32, 32), (0, 0, 0))
    b.paste((255, 0, 0), (8, 8, 24, 24))
    assert change_ratio(a, b) > 0.1
    assert abs_diff(a, b).size == a.size
    assert change_mask(a, b).mode == "L"

    reg = ObjectRegistry()
    reg.upsert("hero", "Alice", shot="s1")
    reg.objects["hero"].aliases.append("alice")
    assert reg.resolve_alias("alice") is not None
    save_registry(reg, tmp_path / "reg.json")
