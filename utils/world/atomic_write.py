"""Atomic file replace via temp + rename.

Invariant: after a crash, kill or power cut, ``path`` holds either its previous content or the
complete new content, never a truncated mix (data is fsynced before ``os.replace``). Text is
encoded as-is, so ``\\n`` stays LF on every OS.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    """Write ``data`` to a sibling temp file, fsync it, then ``os.replace`` it onto ``path``.

    Raises whatever the write or replace raised (``OSError`` for disk or permission problems);
    the temp file is removed first, also on ``KeyboardInterrupt``.
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent), prefix=".tmp-", suffix=dest.suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, dest)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return dest


def atomic_write_text(path: str | Path, text: str, *, encoding: str = "utf-8") -> Path:
    """:func:`atomic_write_bytes` of ``text`` encoded with ``encoding``."""
    return atomic_write_bytes(path, text.encode(encoding))
