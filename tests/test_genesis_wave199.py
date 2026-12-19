"""Genesis wave 199: atomic JSON."""

from __future__ import annotations

from pathlib import Path

from utils.world.atomic_json import atomic_write_json, read_json


def test_atomic_json(tmp_path: Path):
    path = atomic_write_json(tmp_path / "x.json", {"a": 1, "b": [2]})
    assert read_json(path) == {"a": 1, "b": [2]}
