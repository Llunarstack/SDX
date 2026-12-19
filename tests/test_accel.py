"""Optional accelerator and library wiring: FluxCore, HLSL composite fallback, Julia schedule, BLAKE3."""

from __future__ import annotations

import numpy as np
from PIL import Image
from utils.accel.composite import alpha_over
from utils.accel.fluxcore import backend_report, select_backend
from utils.generation.typography import TextLayerSpec, composite_text_layers
from utils.quality.critics import file_blake3


def test_fluxcore_reports_python_fallback():
    report = backend_report()
    assert report["python"] is True
    assert select_backend("norm") in {"triton", "python"}
    assert select_backend("composite") in {"hlsl", "python"}


def test_alpha_over_matches_numpy():
    fg = np.zeros((4, 5, 4), dtype=np.float32)
    bg = np.ones((4, 5, 4), dtype=np.float32)
    fg[..., 3] = 0.25
    out = alpha_over(fg, bg)
    assert out.shape == fg.shape
    assert np.allclose(out[..., :3], 0.75, atol=1e-5)


def test_typography_composite_still_rgb():
    base = Image.new("RGB", (64, 32), (10, 20, 30))
    spec = TextLayerSpec(text="A", x=2, y=2, size=16)
    out, layers, meta = composite_text_layers(base, [spec])
    assert out.mode == "RGB" and out.size == (64, 32)
    assert layers and meta


def test_blake3_optional(tmp_path):
    path = tmp_path / "a.bin"
    path.write_bytes(b"sdx")
    digest = file_blake3(path)
    assert digest == "" or len(digest) == 64


def test_kernelforge_cpu_reference():
    from utils.accel.kernelforge import verify_kernels

    report = verify_kernels(cuda=False)
    assert report["ok"] is True


def test_datagenome_and_hardmine(tmp_path):
    from data.datagenome import caption_genome
    from data.hardmine import rank_hard_examples

    manifest = tmp_path / "m.jsonl"
    manifest.write_text(
        '{"caption": "red apple on a table"}\n{"caption": ""}\n{"text": "blue cup"}\n',
        encoding="utf-8",
    )
    genome = caption_genome(manifest)
    assert genome["rows"] == 3 and genome["missing_caption"] == 1
    hard = rank_hard_examples(manifest, limit=1)
    assert hard and hard[0]["reason"] == "missing_caption"


def test_latentstore_roundtrip(tmp_path):
    import numpy as np
    from data.latentstore import store_array

    src = tmp_path / "lat.npy"
    np.save(src, np.arange(6, dtype=np.float32).reshape(2, 3))
    report = store_array(src, tmp_path / "store")
    assert report["written"]


def test_slang_add_optional():
    from utils.accel.slang_ops import slang_add

    out = slang_add([1.0, 2.0], [3.0, 4.0])
    if out is not None:
        assert list(out) == [4.0, 6.0]


def test_region_overlap_shapely_or_python():
    from types import SimpleNamespace

    from utils.generation.regional import _record_region_overlap

    regions = [
        SimpleNamespace(x1=0.0, y1=0.0, x2=0.5, y2=0.5),
        SimpleNamespace(x1=0.25, y1=0.25, x2=0.75, y2=0.75),
    ]
    assert _record_region_overlap(regions) > 0.0
