"""Genesis wave 61: sepia + checklist CLI."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from scripts.tools import genesis as genesis_cli
from utils.generation.sepia import sepia
from utils.world.project import SdxProjectV0, save_project
from utils.world.schema import Layer, LayerStack


def test_sepia_checklist_cli(tmp_path: Path):
    img = Image.new("RGB", (16, 16), (100, 120, 140))
    assert sepia(img).size == img.size
    stack = LayerStack(width=16, height=16, layers=[Layer(id="a", name="a", rgba_ref="layers/a.png")])
    save_project(tmp_path / "p.sdx", SdxProjectV0(layers=stack), rgb=img, layer_images={"a": img.convert("RGBA")})
    assert genesis_cli.main(["checklist", str(tmp_path / "p.sdx")]) == 0
