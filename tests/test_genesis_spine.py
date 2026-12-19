"""SDX Genesis image spine: world contracts, typography, layers, blender fallback, ops dispatcher."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from utils.generation import layers as nle
from utils.generation import objectspace as osp
from utils.generation import typography as typo
from utils.generation.genesis_ops import GenesisOpsReport, apply_after_save, prepare_blender_controls
from utils.tools.blender_adapter import find_blender, render_control_passes
from utils.world import (
    GenerationTransaction,
    LayerStack,
    SdxProjectV0,
    TransactionError,
    TransactionStore,
    WorldObject,
    WorldState,
    layer_stack_from_dict,
    load_project,
    save_project,
    world_object_from_dict,
)


def test_world_object_round_trip():
    raw = {
        "id": "obj_001",
        "semantic_class": "prop",
        "label": "apple",
        "bbox": [1, 2, 30, 40],
        "locks": ["identity", "geometry"],
        "uncertainty": 0.2,
    }
    obj = world_object_from_dict(raw)
    assert obj.id == "obj_001"
    back = world_object_from_dict(obj.to_dict())
    assert back.bbox == [1, 2, 30, 40]
    assert back.locks == ["identity", "geometry"]
    with pytest.raises(ValueError):
        world_object_from_dict({"id": "x", "semantic_class": "a", "locks": ["nope"]})


def test_layer_stack_deps_dirty():
    stack = LayerStack(
        width=64,
        height=64,
        layers=layer_stack_from_dict(
            {
                "width": 64,
                "height": 64,
                "layers": [
                    {"id": "char", "name": "Char", "kind": "semantic", "z_index": 2, "deps": ["shadow"]},
                    {"id": "shadow", "name": "Shadow", "kind": "shadow", "z_index": 1},
                ],
            }
        ).layers,
    )
    dirty = stack.mark_deps_dirty("char")
    assert dirty == ["shadow"]
    assert stack.layers[1].dirty_deps is True


def test_transaction_commit_and_rollback():
    tx = GenerationTransaction(target="obj_1", operation="change_material", payload={"material": "leather"})
    snap = {"material": "cloth"}
    tx.begin(snap)
    tx.verify(ok=True, details={"check": "appearance"})
    tx.commit()
    assert tx.status == "committed"
    with pytest.raises(TransactionError):
        tx.roll_back()

    tx2 = GenerationTransaction(target="obj_1", operation="move")
    tx2.begin({"x": 0})
    tx2.verify(ok=False)
    restored = tx2.roll_back()
    assert restored == {"x": 0}
    assert tx2.status == "rolled_back"


def test_transaction_store_jsonl(tmp_path: Path):
    store = TransactionStore(tmp_path / "history")
    tx = GenerationTransaction(target="a", operation="edit")
    tx.begin({"v": 1})
    store.append(tx)
    loaded = store.load_all()
    assert len(loaded) == 1 and loaded[0].target == "a"


def test_sdx_project_save_load(tmp_path: Path):
    rgb = Image.new("RGB", (32, 24), (10, 20, 30))
    stack = LayerStack(
        width=32,
        height=24,
        layers=layer_stack_from_dict(
            {
                "width": 32,
                "height": 24,
                "layers": [{"id": "bg", "name": "BG", "kind": "background", "rgba_ref": "layers/bg.png"}],
            }
        ).layers,
    )
    layer_images = {"bg": Image.new("RGBA", (32, 24), (10, 20, 30, 255))}
    proj = SdxProjectV0(
        prompt="test",
        seed=7,
        world=WorldState(objects=[WorldObject(id="obj_0", semantic_class="background")]),
        layers=stack,
    )
    root = save_project(tmp_path / "demo.sdx", proj, rgb=rgb, layer_images=layer_images)
    assert (root / "project.json").is_file()
    assert (root / "rgb.png").is_file()
    assert (root / "layers" / "bg.png").is_file()
    loaded = load_project(root)
    assert loaded.prompt == "test" and loaded.seed == 7
    assert loaded.layers is not None and loaded.layers.layers[0].id == "bg"


def test_save_project_keeps_previous_manifest_when_replace_fails(tmp_path: Path, monkeypatch):
    root = save_project(tmp_path / "demo.sdx", SdxProjectV0(prompt="first", seed=1))
    before = (root / "project.json").read_text(encoding="utf-8")

    def _boom(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr("utils.world.atomic_write.os.replace", _boom)
    with pytest.raises(OSError, match="replace failed"):
        save_project(root, SdxProjectV0(prompt="second", seed=2))
    assert (root / "project.json").read_text(encoding="utf-8") == before
    assert load_project(root).prompt == "first"


def test_typography_parse_and_composite(tmp_path: Path):
    spec = typo.parse_text_layer_spec("HELLO@5,5,24")
    assert spec.text == "HELLO" and spec.x == 5 and spec.size == 24
    with pytest.raises(ValueError):
        typo.parse_text_layer_spec("nocoords")
    base = Image.new("RGB", (128, 64), (0, 0, 0))
    out, layers, meta = typo.composite_text_layers(base, [spec])
    assert out.size == (128, 64)
    assert len(layers) == 1 and layers[0].mode == "RGBA"
    assert meta[0]["text"] == "HELLO"
    # Glyphs should light up some pixels
    assert np.asarray(layers[0])[..., 3].max() > 0
    layout = tmp_path / "layout.json"
    layout.write_text(json.dumps([{"text": "AB", "x": 2, "y": 2, "size": 18}]), encoding="utf-8")
    specs = typo.load_text_layout(layout)
    assert specs[0].text == "AB"


def test_typography_ocr_hook_returns_dict():
    img = Image.new("RGB", (64, 32), (255, 255, 255))
    result = typo.verify_text_with_ocr(img, "X")
    assert "ok" in result and "score" in result and "backend" in result


def test_layers_from_objectspace(tmp_path: Path):
    img_path = tmp_path / "gen.png"
    Image.new("RGB", (64, 48), (40, 90, 160)).save(img_path)
    out = tmp_path / "objs"

    def stub(image: Image.Image, labels: list[str]):
        m = Image.new("L", image.size, 0)
        m.paste(255, (8, 10, 30, 22))
        return [("car", (8, 10, 30, 22), m, 0.9)]

    osp.split_objects(img_path, out, labels=["car"], segmenter=stub)
    stack, layer_images, world = nle.layers_from_objectspace(img_path, out / "objects.json")
    assert stack.width == 64 and any(L.kind == "background" for L in stack.layers)
    assert any(L.kind == "semantic" for L in stack.layers)
    shadows = [L for L in stack.layers if L.kind == "shadow"]
    assert shadows and not shadows[0].dirty_deps
    assert np.asarray(layer_images[shadows[0].id])[..., 3].max() > 0  # contact shadow has alpha
    assert world.objects and world.objects[0].label == "car"
    composed = nle.composite_layers(stack, layer_images)
    assert composed.size == (64, 48)
    dirty = nle.move_layer(stack, layer_images, "layer_obj_000", dx=3, dy=1)
    assert "layer_shadow_obj_000" in dirty
    # move refreshes shadow → dirty cleared
    assert not next(L for L in stack.layers if L.id == "layer_shadow_obj_000").dirty_deps
    proj = nle.export_layer_stack(tmp_path / "proj.sdx", stack, layer_images, world=world, rgb=composed)
    assert (proj / "project.json").is_file()


def test_blender_synthetic_fallback(tmp_path: Path):
    # Force missing blender by passing a nonsense bin and still allowing synthetic
    result = render_control_passes(
        tmp_path / "ctrl",
        width=64,
        height=48,
        blender_bin=str(tmp_path / "no_such_blender.exe"),
        synthetic_fallback=True,
    )
    # find_blender with explicit missing file returns None → blocked-by-tool + synthetic
    assert result.passes.keys() >= {"depth", "normal", "pose", "seg"}
    for p in result.passes.values():
        assert p.is_file()
    argv = result.control_argv()
    assert any(a.startswith(str(result.passes["depth"])) for a in argv)
    # find_blender itself should not crash
    assert find_blender(str(tmp_path / "missing")) is None


def test_genesis_ops_typography_after_save(tmp_path: Path):
    img = tmp_path / "out.png"
    Image.new("RGB", (100, 50), (20, 20, 20)).save(img)

    class Args:
        genesis_ops = True
        text_layer = ["SDX@4,4,20"]
        text_layout = ""
        verify_text = True
        sdx_project = ""
        genesis_objects = ""
        genesis_report = str(tmp_path / "report.json")
        prompt = "sign"
        seed = 1

    report = apply_after_save(Args(), img)
    assert "typography" in report.ran
    assert Path(Args.genesis_report).is_file()
    # Image should have changed (text pixels)
    arr = np.asarray(Image.open(img))
    assert arr.max() > 20


def test_genesis_ops_prepare_blender_injects_control(tmp_path: Path):
    class Args:
        blender_controls = True
        blender_out = str(tmp_path / "b")
        blender_bin = str(tmp_path / "missing_blender")
        width = 64
        height = 48
        out = str(tmp_path / "x.png")
        control = []
        control_image = ""
        control_type = "auto"

    args = Args()
    report = prepare_blender_controls(args)
    assert isinstance(report, GenesisOpsReport)
    assert args.control  # injected path:type:scale fragments
    assert args.control_image


def test_genesis_cli_typography(tmp_path: Path):
    from scripts.tools import genesis as genesis_cli

    img = tmp_path / "in.png"
    Image.new("RGB", (80, 40), (0, 0, 0)).save(img)
    out = tmp_path / "out.png"
    rc = genesis_cli.main(["typography", "--image", str(img), "--out", str(out), "--text-layer", "OK@2,2,16"])
    assert rc == 0 and out.is_file()
