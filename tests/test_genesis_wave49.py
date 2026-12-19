"""Genesis wave 49: run manifest."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from utils.world.run_manifest import write_run_manifest


def test_run_manifest(tmp_path: Path):
    out = tmp_path / "o.png"
    out.write_bytes(b"x")
    args = SimpleNamespace(prompt="hi", seed=1, steps=20, width=64, height=64, ckpt="x.pt")
    side = write_run_manifest(out, args=args, extra={"wave": 49})
    assert side.is_file()
    assert "hi" in side.read_text(encoding="utf-8")
