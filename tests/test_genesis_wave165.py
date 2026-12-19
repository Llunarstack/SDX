"""Genesis wave 165: atomic manifest IO."""

from __future__ import annotations

from pathlib import Path

from utils.world.manifest_io import read_manifest, write_manifest


def test_manifest_roundtrip(tmp_path: Path):
    path = write_manifest(tmp_path / "run.json", {"seed": 7, "steps": 3})
    data = read_manifest(path)
    assert data == {"seed": 7, "steps": 3}
