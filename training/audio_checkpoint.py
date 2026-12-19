"""Save/load AudioDiT scaffold checkpoints (state_dict + tiny metadata)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from models.audio_dit_scaffold import AudioDiT, build_tiny_audio_dit
from utils.modeling.checkpoints import atomic_torch_save


def save_audio_dit(path: str | Path, model: AudioDiT, *, meta: dict[str, Any] | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": "AudioDiT",
        "status": "untrained-scaffold",
        "state_dict": model.state_dict(),
        "config": {
            "in_channels": model.in_channels,
            "patch_f": model.patch_f,
            "patch_t": model.patch_t,
            "dim": model.dim,
            "out_channels": model.out_channels,
            "depth": len(model.blocks),
            "heads": int(model.blocks[0].attn.num_heads) if model.blocks else 4,
        },
        "meta": meta or {},
    }
    atomic_torch_save(payload, path)
    return path


def load_audio_dit(path: str | Path, *, map_location: str | torch.device = "cpu") -> AudioDiT:
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise TypeError("expected AudioDiT checkpoint dict with state_dict")
    cfg = dict(payload.get("config") or {})
    depth = int(cfg.pop("depth", 2))
    heads = int(cfg.pop("heads", 4))
    allowed = {"in_channels", "patch_f", "patch_t", "dim", "out_channels"}
    model = AudioDiT(depth=depth, heads=heads, **{k: v for k, v in cfg.items() if k in allowed})
    model.load_state_dict(payload["state_dict"])
    return model


def smoke_roundtrip(path: str | Path) -> dict[str, Any]:
    model = build_tiny_audio_dit()
    save_audio_dit(path, model, meta={"note": "smoke"})
    loaded = load_audio_dit(path)
    x = torch.randn(1, 2, 32, 32)
    t = torch.tensor([0.2])
    with torch.no_grad():
        a = model(x, t)
        b = loaded(x, t)
    err = float((a - b).abs().max())
    return {"max_err": err, "status": "ok" if err < 1e-5 else "mismatch"}
