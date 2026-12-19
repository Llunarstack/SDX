"""Genesis wave 60: ISO noise, export checklist."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from utils.generation.iso_noise import iso_noise
from utils.world.export_checklist import check_project
from utils.world.project import SdxProjectV0, save_project
from utils.world.schema import Layer, LayerStack


def test_iso_and_checklist(tmp_path: Path):
    img = Image.new("RGB", (24, 24), (100, 100, 100))
    noisy = iso_noise(img, iso=1600, seed=1)
    assert noisy.size == img.size
    stack = LayerStack(width=24, height=24, layers=[Layer(id="a", name="a", rgba_ref="layers/a.png")])
    proj = SdxProjectV0(prompt="t", layers=stack)
    save_project(tmp_path / "p.sdx", proj, rgb=img, layer_images={"a": img.convert("RGBA")})
    report = check_project(tmp_path / "p.sdx")
    assert report.ok
