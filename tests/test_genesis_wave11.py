"""Genesis wave 11: PSD export, Photopea block, diff compiler, audio hooks, council."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from training.audio_dit_hooks import smoke_train
from utils.agentic.creative_council import convene
from utils.generation.export_psd import write_psd_simple
from utils.tools.photopea_adapter import open_project
from utils.world.diff_compiler import SoftLayoutCompiler, compile_step_demo, soft_box_mask


def test_psd_writes_header(tmp_path: Path):
    a = Image.new("RGB", (16, 16), (255, 0, 0))
    b = Image.new("RGB", (16, 16), (0, 0, 255))
    out = write_psd_simple(tmp_path / "t.psd", [("red", a), ("blue", b)])
    raw = out.read_bytes()
    assert raw[:4] == b"8BPS"
    assert len(raw) > 200


def test_photopea_blocked(tmp_path: Path):
    p = tmp_path / "x.ora"
    p.write_text("stub")
    r = open_project(p)
    assert r.status == "blocked-by-tool"


def test_diff_compiler_grad_and_demo():
    cx = torch.tensor(8.0, requires_grad=True)
    cy = torch.tensor(8.0, requires_grad=True)
    m = soft_box_mask(16, 16, cx=cx, cy=cy, half_w=torch.tensor(3.0), half_h=torch.tensor(3.0))
    m.sum().backward()
    assert cx.grad is not None
    model = SoftLayoutCompiler(16, 16, n_boxes=1)
    out = model()
    assert out.shape == (3, 16, 16)
    demo = compile_step_demo(steps=3)
    assert demo["improved"]


def test_audio_hooks_and_council():
    stats = smoke_train(steps=2)
    assert stats["status"] == "scaffold-ok"
    img = Image.new("RGB", (32, 32), (40, 40, 40))
    report = convene(img, intent="moody night market")
    assert len(report.advice) >= 2
