"""Genesis wave-2: WorldIR/proof, ORA, HVE router, adaptive denoise, counterfactuals."""

from __future__ import annotations

import zipfile
from pathlib import Path

import torch
from data.counterfactual import load_manifest, synthesize_curriculum, synthesize_family
from PIL import Image
from utils.generation import objectspace as osp
from utils.generation.adaptive_denoise import difficulty_map, inject_adaptive_denoise, make_adaptive_idea
from utils.generation.export_ora import write_ora
from utils.generation.layers import contact_shadow_rgba, layers_from_objectspace
from utils.tools.hve import ToolKind, execute_decision, route_request
from utils.world.compiler import evaluate_proof, world_from_blueprint, world_from_prompt
from utils.world.schema import Layer, LayerStack


def test_world_from_blueprint_and_proof():
    bp = {
        "prompt": "exactly three red apples and a blue glass",
        "objects": [
            {"id": "apple_1", "noun": "apple", "phrase": "red apples", "count": 3, "attributes": ["red"]},
            {"id": "glass_1", "noun": "glass", "phrase": "blue glass", "count": 1, "attributes": ["blue"]},
        ],
        "relations": [{"subject": "apple_1", "relation": "beside", "object": "glass_1"}],
        "text": ["FRESH"],
        "style": {"medium": "photo"},
        "lighting": {"key_side": "left"},
        "camera": {"shot": "close-up"},
    }
    world, proof = world_from_blueprint(bp, width=64, height=64)
    assert len(world.objects) == 2
    kinds = {i.kind for i in proof.items}
    assert "count" in kinds and "text" in kinds and "relation" in kinds
    evaluate_proof(proof, detected_labels=["apple", "glass"], detected_counts={"apple": 3})
    statuses = {i.id: i.status for i in proof.items}
    assert statuses["obj:apple_1"] == "verified"
    assert statuses["count:apple_1"] == "verified"
    assert statuses["text:FRESH"] == "uncertain"  # OCR not run


def test_world_from_prompt_smoke():
    world, proof = world_from_prompt("a red cube left of a blue sphere")
    assert world.objects or proof.items  # planners may yield objects and/or proof items
    assert proof.prompt


def test_ora_export_roundtrip(tmp_path: Path):
    stack = LayerStack(
        width=32,
        height=24,
        layers=[
            Layer(id="bg", name="BG", kind="background", z_index=0),
            Layer(id="fg", name="FG", kind="semantic", z_index=1),
        ],
    )
    layer_images = {
        "bg": Image.new("RGBA", (32, 24), (10, 20, 30, 255)),
        "fg": Image.new("RGBA", (32, 24), (200, 0, 0, 128)),
    }
    ora = write_ora(tmp_path / "x.ora", stack, layer_images, meta={"k": 1})
    assert ora.is_file()
    with zipfile.ZipFile(ora) as zf:
        names = set(zf.namelist())
        assert "mimetype" in names and "stack.xml" in names and "mergedimage.png" in names
        assert zf.read("mimetype") == b"image/openraster"


def test_hve_router():
    assert route_request("add exact typography to the storefront").tool == ToolKind.TYPOGRAPHY
    assert route_request("render blender pose depth").tool == ToolKind.BLENDER_CONTROLS
    assert route_request("inpaint the broken hand").tool == ToolKind.LAYER_REGEN
    out = execute_decision(
        route_request("ocr check"),
        image=Image.new("RGB", (16, 16), (255, 255, 255)),
        expected="X",
    )
    assert out["status"] == "ok" and "score" in out


def test_adaptive_denoise_step():
    x_prev = torch.zeros(1, 4, 16, 16)
    x_new = torch.randn(1, 4, 16, 16)
    x0 = x_new.clone()
    idea = make_adaptive_idea(0.8)
    from utils.ideas import Ctx

    ctx = Ctx(idea.name, 0.8, seed=0)
    ctx.n, ctx.i = 10, 5
    out = idea.fn(x_new, x_prev, x0, ctx)
    assert out.shape == x_new.shape
    dmap = difficulty_map(x_new)
    assert dmap.shape == (1, 1, 16, 16) and float(dmap.min()) >= 0 and float(dmap.max()) <= 1
    stack = inject_adaptive_denoise(None, strength=0.5, seed=1)
    assert stack and "genesis_adaptive_denoise" in stack.names()


def test_counterfactual_curriculum(tmp_path: Path):
    pairs = synthesize_curriculum(tmp_path, changes=["color", "count"], n_per_change=1)
    assert len(pairs) == 2
    assert (tmp_path / "manifest.json").is_file()
    loaded = load_manifest(tmp_path / "manifest.json")
    assert loaded[0].change in ("color", "count")
    pair = synthesize_family(tmp_path / "one", "color_x", change="color")
    assert (tmp_path / "one" / pair.base_image).is_file()


def test_contact_shadow_and_ora_from_objectspace(tmp_path: Path):
    img_path = tmp_path / "g.png"
    Image.new("RGB", (48, 32), (80, 80, 90)).save(img_path)
    out = tmp_path / "objs"

    def stub(image, labels):
        m = Image.new("L", image.size, 0)
        m.paste(255, (10, 8, 30, 24))
        return [("box", (10, 8, 30, 24), m, 1.0)]

    osp.split_objects(img_path, out, labels=["box"], segmenter=stub)
    stack, layer_images, _world = layers_from_objectspace(img_path, out / "objects.json")
    shadow = contact_shadow_rgba(Image.open(out / "mask_000.png"), size=(48, 32))
    assert shadow.size == (48, 32)
    ora = write_ora(tmp_path / "layers.ora", stack, layer_images)
    assert zipfile.is_zipfile(ora)
