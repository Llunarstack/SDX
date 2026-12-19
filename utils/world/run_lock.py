"""Simple exclusive run lock file for multi-job hosts."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RunLock:
    path: Path
    acquired: bool = False

    def acquire(self, *, stale_sec: float = 3600.0) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            age = time.time() - self.path.stat().st_mtime
            if age < stale_sec:
                return False
            self.path.unlink(missing_ok=True)
        self.path.write_text(f"pid={os.getpid()}\nts={time.time()}\n", encoding="utf-8")
        self.acquired = True
        return True

    def release(self) -> None:
        if self.acquired and self.path.exists():
            self.path.unlink(missing_ok=True)
        self.acquired = False

    def __enter__(self) -> RunLock:
        if not self.acquire():
            raise RuntimeError(f"lock busy: {self.path}")
        return self

    def __exit__(self, *args: object) -> None:
        self.release()
