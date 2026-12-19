"""LatentStore: optional Zarr / LMDB / Zstandard / LZ4 copies of an existing array file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def store_array(src: Path, dest_dir: Path) -> dict[str, Any]:
    """Write optional compressed copies of ``src`` (``.npy`` or raw bytes). Original file is kept."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"src": str(src), "written": []}
    raw = src.read_bytes()
    array = None
    if src.suffix == ".npy":
        array = np.load(src)
    try:
        import zstandard

        out = dest_dir / (src.name + ".zst")
        out.write_bytes(zstandard.ZstdCompressor(level=3).compress(raw))
        report["written"].append(str(out))
    except ImportError:
        report["zstd"] = "not installed"
    try:
        import lz4.frame

        out = dest_dir / (src.name + ".lz4")
        out.write_bytes(lz4.frame.compress(raw))
        report["written"].append(str(out))
    except ImportError:
        report["lz4"] = "not installed"
    if array is not None:
        try:
            import zarr

            zpath = dest_dir / (src.stem + ".zarr")
            zarr.save(str(zpath), array)
            report["written"].append(str(zpath))
        except ImportError:
            report["zarr"] = "not installed"
    try:
        import lmdb

        env = lmdb.open(str(dest_dir / "lmdb"), map_size=max(1 << 26, len(raw) * 4))
        with env.begin(write=True) as txn:
            txn.put(src.name.encode("utf-8"), raw)
        env.close()
        report["written"].append(str(dest_dir / "lmdb"))
    except ImportError:
        report["lmdb"] = "not installed"
    return report
