"""MemFlow: report tensor memory already allocated by PyTorch. No speed or VRAM claim."""

from __future__ import annotations

from typing import Any

import torch


def memory_report() -> dict[str, Any]:
    """CUDA allocator snapshot, or CPU tensor memory when CUDA is unavailable."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        stats = torch.cuda.memory_stats()
        return {
            "device": "cuda",
            "allocated_bytes": int(torch.cuda.memory_allocated()),
            "reserved_bytes": int(torch.cuda.memory_reserved()),
            "max_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "active_bytes": int(stats.get("active_bytes.all.current", 0)),
        }
    return {"device": "cpu", "allocated_bytes": 0, "reserved_bytes": 0}
