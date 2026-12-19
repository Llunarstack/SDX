"""JSONL digest stays the same with or without the optional Polars reader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from data.manifest_utils import _digest_jsonl_polars, digest_jsonl


def test_digest_jsonl_counts_and_caption_percentiles(tmp_path: Path):
    path = tmp_path / "m.jsonl"
    rows = [
        {"image_path": "a.png", "caption": "aa"},
        {"image_path": "b.png", "caption": "bbbb"},
        {"path": "c.png", "text": "cccccc"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    digest = digest_jsonl(path)
    assert digest["lines_read"] == 3
    assert digest["json_parse_errors"] == 0
    assert digest["rows_with_image_field"] == 3
    assert digest["rows_with_caption_like"] == 3
    assert digest["caption_len_chars"]["min"] == 2
    assert digest["caption_len_chars"]["max"] == 6
    assert digest["sample_image_paths"] == ["a.png", "b.png", "c.png"]
    pytest.importorskip("polars")
    accelerated = _digest_jsonl_polars(path, max_key_samples=12)
    assert accelerated == digest


def test_digest_jsonl_counts_parse_errors(tmp_path: Path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"image_path":"a.png","caption":"ok"}\nnot-json\n', encoding="utf-8")
    digest = digest_jsonl(path)
    assert digest["lines_read"] == 2
    assert digest["json_parse_errors"] == 1
    assert digest["rows_with_caption_like"] == 1
