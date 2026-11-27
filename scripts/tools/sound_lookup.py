#!/usr/bin/env python3
"""Look sounds up in a local WAV library by text and/or by example (``utils.audio.sound_library``).

    python -m scripts.tools sound_lookup --library data/sfx --query "rain on a tin roof" -k 5
    python -m scripts.tools sound_lookup --library data/sfx --like take3.wav --query "rain" --text-weight 0.3

The index (``<library>/.sound_index.json`` unless ``--index``) is built on first use and refreshed incrementally.
Prints rank, score, path, duration, license and attribution ("unknown" when the clip has no provenance sidecar).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from utils.audio.sound_library import SoundLibrary  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m scripts.tools sound_lookup", description="Look sounds up in a local WAV library."
    )
    p.add_argument("--library", required=True, help="Folder of WAV clips (searched recursively)")
    p.add_argument("--index", default="", help="Index JSON path (default <library>/.sound_index.json)")
    p.add_argument("--query", default="", help="Text query (BM25 over captions, tags, file names)")
    p.add_argument("--like", default="", help="Example WAV: rank by acoustic similarity")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--text-weight", type=float, default=0.5, help="Text share of the score when both are given")
    args = p.parse_args(argv)
    if not args.query and not args.like:
        p.error("give --query and/or --like")

    lib = SoundLibrary.build(args.library, args.index or None)
    hits = lib.search(args.query or None, args.like or None, args.k, text_weight=args.text_weight)
    print(f"{len(lib)} clips indexed in {lib.index_path}")
    if not hits:
        print("No matches.")
    for rank, h in enumerate(hits, 1):
        r = h.record
        print(f'{rank:2d}. {h.score:.3f}  {lib.abspath(r)}  ({r.duration:.2f} s)  "{r.text}"')
        print(f"      license: {r.license} | attribution: {r.attribution} | source: {r.source}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
