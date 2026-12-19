"""Audio DiT scaffold (untrained): the spectrogram-patch transformer behind the Genesis ``training/audio_*`` wrappers.

Status: **implemented-untrained**; the forward pass is tested on CPU with random weights. The real audio generator
is :mod:`models.audio_dit` (flow matching over the exact complex STFT, trained and sampled by
:mod:`pipelines.audio.audio_dit`). This module keeps the scaffold's own API (``cond`` dicts, patchified spectrograms)
working for those wrappers until they move onto the real model.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn


def _timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class AudioDiTBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 2))

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.ada(t_emb).chunk(2, dim=-1)
        h = self.norm1(x) * (1 + scale[:, None, :]) + shift[:, None, :]
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return x


class AudioDiT(nn.Module):
    """Patchify a (B, C, F, T) spectrogram-like tensor and denoise with a small DiT."""

    def __init__(
        self,
        *,
        in_channels: int = 2,
        patch_f: int = 8,
        patch_t: int = 8,
        dim: int = 256,
        depth: int = 4,
        heads: int = 4,
        out_channels: int | None = None,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.patch_f = patch_f
        self.patch_t = patch_t
        self.dim = dim
        self.out_channels = out_channels or in_channels
        self.pack = nn.Conv2d(in_channels, dim, kernel_size=(patch_f, patch_t), stride=(patch_f, patch_t))
        self.t_proj = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.cond_proj = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([AudioDiTBlock(dim, heads=heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.unpack = nn.Linear(dim, self.out_channels * patch_f * patch_t)

    def _cond_vector(
        self, cond: dict[str, Any] | None, batch: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Map optional ``cond['emb']`` (B,D) or ``cond['token_ids']`` into a DiT bias."""
        if cond is None:
            return torch.zeros(batch, self.dim, device=device, dtype=dtype)
        if "emb" in cond:
            emb = cond["emb"]
            if not isinstance(emb, torch.Tensor):
                emb = torch.as_tensor(emb, device=device, dtype=dtype)
            if emb.ndim == 1:
                emb = emb.unsqueeze(0).expand(batch, -1)
            if emb.shape[-1] != self.dim:
                # project / pad / trim to dim
                if emb.shape[-1] < self.dim:
                    pad = torch.zeros(emb.shape[0], self.dim - emb.shape[-1], device=device, dtype=dtype)
                    emb = torch.cat([emb.to(dtype=dtype), pad], dim=-1)
                else:
                    emb = emb[..., : self.dim].to(dtype=dtype)
            return self.cond_proj(emb.to(device=device, dtype=dtype))
        if "token_ids" in cond:
            ids = cond["token_ids"]
            if not isinstance(ids, torch.Tensor):
                ids = torch.as_tensor(ids, device=device, dtype=torch.long)
            # hash-bucket embedding without a vocab table (scaffold)
            buckets = (ids.long() % 9973).float().unsqueeze(-1)
            if buckets.ndim == 1:
                buckets = buckets.unsqueeze(0)
            # mean over sequence → (B,1) then broadcast features
            if buckets.ndim == 2:
                summed = buckets.mean(dim=1, keepdim=True)
            else:
                summed = buckets.reshape(batch, -1).mean(dim=1, keepdim=True)
            base = summed.expand(batch, self.dim) / float(self.dim)
            return self.cond_proj(base.to(dtype=dtype))
        return torch.zeros(batch, self.dim, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: dict[str, Any] | None = None) -> torch.Tensor:
        """``x``: (B,C,F,T) with F%patch_f==0 and T%patch_t==0; ``t``: (B,) in [0,1] or timesteps.

        Optional ``cond`` may include ``emb`` (B, dim-ish) or ``token_ids`` (B, L) for text/event bias.
        """
        b, c, f, tt = x.shape
        if f % self.patch_f or tt % self.patch_t:
            raise ValueError(f"F,T must be divisible by patch sizes; got {(f, tt)}")
        tokens = self.pack(x).flatten(2).transpose(1, 2)  # B,N,D
        t_emb = self.t_proj(_timestep_embedding(t, self.dim).to(dtype=tokens.dtype))
        t_emb = t_emb + self._cond_vector(cond, b, tokens.device, tokens.dtype)
        for blk in self.blocks:
            tokens = blk(tokens, t_emb)
        tokens = self.norm(tokens)
        packed = self.unpack(tokens)  # B,N,C*pf*pt
        nf, nt = f // self.patch_f, tt // self.patch_t
        packed = packed.transpose(1, 2).reshape(b, self.out_channels, self.patch_f, self.patch_t, nf, nt)
        packed = packed.permute(0, 1, 4, 2, 5, 3).reshape(b, self.out_channels, f, tt)
        return packed


def build_tiny_audio_dit(**kwargs: Any) -> AudioDiT:
    cfg = dict(in_channels=2, patch_f=4, patch_t=4, dim=64, depth=2, heads=2)
    cfg.update(kwargs)
    return AudioDiT(**cfg)
