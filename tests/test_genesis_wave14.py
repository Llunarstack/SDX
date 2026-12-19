"""Genesis wave 14: batch export pack, attention map, CLI smoke."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from scripts.tools import genesis as genesis_cli
from utils.generation.batch_export import export_pack
from utils.quality.attention_map import attention_heatmap, focal_balance_score
from utils.world.schema import Layer, LayerStack


def test_export_pack_and_attention(tmp_path: Path):
    stack = LayerStack(
        width=24,
        height=24,
        layers=[Layer(id="a", name="a", z_index=0), Layer(id="b", name="b", z_index=1)],
    )
    imgs = {
        "a": Image.new("RGBA", (24, 24), (255, 0, 0, 255)),
        "b": Image.new("RGBA", (24, 24), (0, 255, 0, 128)),
    }
    report = export_pack(tmp_path, "pack", stack, imgs)
    assert any(p.endswith(".png") for p in report.written)
    assert any(p.endswith(".ora") for p in report.written)
    assert any(p.endswith(".psd") for p in report.written)
    assert not report.errors
    heat = attention_heatmap(Image.new("RGB", (48, 32), (30, 30, 30)))
    scores = focal_balance_score(heat)
    assert "center_mass" in scores


def test_genesis_cli_storyboard_and_council(tmp_path: Path):
    assert genesis_cli.main(["storyboard", "--objective", "a chase through rain"]) == 0
    img = tmp_path / "x.png"
    Image.new("RGB", (16, 16), (10, 10, 10)).save(img)
    assert genesis_cli.main(["council", "--image", str(img), "--intent", "noir alley"]) == 0
    assert genesis_cli.main(["attention", "--image", str(img), "--out", str(tmp_path / "h.png")]) == 0
