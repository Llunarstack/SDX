"""Genesis wave 13: NWOS session, depth layers, color manage."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from utils.generation.color_manage import ensure_srgb, exposure_ev, linear_to_srgb, srgb_to_linear
from utils.generation.depth_layers import depth_preview_rgb, order_layers_by_depth
from utils.world.nwos import NWOSSession, load_session, save_session
from utils.world.schema import Layer, LayerStack


def test_nwos_roundtrip(tmp_path: Path):
    s = NWOSSession(id="sess1", title="mix")
    s.attach("image", tmp_path / "a.png")
    s.attach("audio", tmp_path / "a.wav", role="bed")
    assert s.focus == "image"
    p = save_session(s, tmp_path / "nwos.json")
    s2 = load_session(p)
    assert len(s2.handles) == 2
    assert len(s2.by_modality("audio")) == 1


def test_depth_order_and_color():
    stack = LayerStack(
        width=32,
        height=32,
        layers=[
            Layer(id="far", name="far", z_index=5),
            Layer(id="near", name="near", z_index=0),
        ],
    )
    depth = Image.new("L", (32, 32), 40)
    depth.paste(220, (0, 0, 16, 32))
    masks = {
        "far": Image.new("L", (32, 32), 0),
        "near": Image.new("L", (32, 32), 0),
    }
    masks["far"].paste(255, (16, 0, 32, 32))
    masks["near"].paste(255, (0, 0, 16, 32))
    ordered = order_layers_by_depth(stack, depth, masks)
    z = {L.id: L.z_index for L in ordered.layers}
    assert z["far"] < z["near"]
    prev = depth_preview_rgb(depth)
    assert prev.size == depth.size
    img = Image.new("RGB", (16, 16), (128, 128, 128))
    out, state = ensure_srgb(img)
    assert state.working_space == "srgb"
    assert exposure_ev(out, 1.0).size == out.size
    assert linear_to_srgb(srgb_to_linear(img)).size == img.size
