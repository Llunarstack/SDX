"""Tiny waveform dataset wrapper feeding ``batch_from_waveforms`` (scaffold)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class WaveItem:
    path: str
    samples: np.ndarray
    sr: int = 22050


class WaveformFolder:
    """Load ``.npy`` mono waveforms (or generate silence placeholders)."""

    def __init__(self, root: str | Path | None = None, *, synthetic: int = 0, length: int = 2048) -> None:
        self.root = Path(root) if root else None
        self.items: list[WaveItem] = []
        if self.root and self.root.is_dir():
            for p in sorted(self.root.glob("*.npy")):
                arr = np.load(p)
                self.items.append(WaveItem(path=str(p), samples=np.asarray(arr, dtype=np.float32).reshape(-1)))
        for i in range(synthetic):
            t = np.linspace(0, 1, length, dtype=np.float32)
            freq = 110.0 * (i + 1)
            self.items.append(WaveItem(path=f"synthetic:{i}", samples=np.sin(2 * np.pi * freq * t)))

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self) -> Iterator[WaveItem]:
        return iter(self.items)

    def batches(self, size: int = 2) -> Iterator[list[np.ndarray]]:
        buf: list[np.ndarray] = []
        for item in self.items:
            buf.append(item.samples)
            if len(buf) >= size:
                yield buf
                buf = []
        if buf:
            yield buf

    def torch_batches(self, size: int = 2, **kwargs: Any) -> Iterator[Any]:
        from training.audio_dit_hooks import batch_from_waveforms

        for waves in self.batches(size):
            yield batch_from_waveforms(waves, **kwargs)
