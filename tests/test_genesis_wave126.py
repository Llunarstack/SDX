"""Genesis wave 126: --look post-save helper."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from PIL import Image
from utils.generation.look_cli_args import maybe_apply_look


def test_maybe_apply_look(tmp_path: Path):
    src = tmp_path / "out.png"
    Image.new("RGB", (16, 16), (100, 80, 60)).save(src)
    args = SimpleNamespace(look="sepia")
    dest = maybe_apply_look(args, src)
    assert dest is not None and dest.is_file()
    assert maybe_apply_look(SimpleNamespace(look=""), src) is None
