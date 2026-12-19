"""Differentiable visual compiler scaffold (experimental / untrained).

Provides torch-friendly soft raster ops so a future training loop can backprop
through layout parameters into pixel losses. Not a product compiler — use
``utils.world.compiler`` for discrete proof checks.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def soft_box_mask(
    height: int,
    width: int,
    *,
    cx: torch.Tensor,
    cy: torch.Tensor,
    half_w: torch.Tensor,
    half_h: torch.Tensor,
    temperature: float = 8.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Differentiable axis-aligned soft rectangle mask ``(H,W)`` in [0,1].

    ``cx,cy,half_w,half_h`` are scalar tensors (may require grad).
    """
    device = device or cx.device
    ys = torch.linspace(0, height - 1, height, device=device, dtype=dtype)
    xs = torch.linspace(0, width - 1, width, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    # Smooth inside distance
    dx = (torch.abs(xx - cx) - half_w) * temperature
    dy = (torch.abs(yy - cy) - half_h) * temperature
    # Soft AND of x/y inside
    mx = torch.sigmoid(-dx)
    my = torch.sigmoid(-dy)
    return mx * my


def composite_soft(
    background: torch.Tensor,
    foreground: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Alpha-composite ``fg`` over ``bg`` with soft ``mask``. Shapes: (C,H,W) / (H,W)."""
    if mask.ndim == 2:
        mask = mask[None]
    return background * (1 - mask) + foreground * mask


def layout_loss(
    rendered: torch.Tensor,
    target: torch.Tensor,
    *,
    reduction: str = "mean",
) -> torch.Tensor:
    """L1 pixel loss for compiler training loops."""
    return F.l1_loss(rendered, target, reduction=reduction)


class SoftLayoutCompiler(torch.nn.Module):
    """Tiny parameterised soft layout: N colored boxes over a canvas."""

    def __init__(self, height: int, width: int, n_boxes: int = 2, channels: int = 3) -> None:
        super().__init__()
        self.height = height
        self.width = width
        self.channels = channels
        # Normalized params in (0,1) then scaled in forward
        self.cx = torch.nn.Parameter(torch.rand(n_boxes))
        self.cy = torch.nn.Parameter(torch.rand(n_boxes))
        self.hw = torch.nn.Parameter(torch.rand(n_boxes) * 0.2 + 0.05)
        self.hh = torch.nn.Parameter(torch.rand(n_boxes) * 0.2 + 0.05)
        self.color = torch.nn.Parameter(torch.rand(n_boxes, channels))

    def forward(self, background: torch.Tensor | None = None) -> torch.Tensor:
        device = self.cx.device
        if background is None:
            bg = torch.zeros(self.channels, self.height, self.width, device=device)
        else:
            bg = background
        canvas = bg
        for i in range(self.cx.numel()):
            cx = self.cx[i] * (self.width - 1)
            cy = self.cy[i] * (self.height - 1)
            half_w = self.hw[i] * self.width
            half_h = self.hh[i] * self.height
            m = soft_box_mask(
                self.height,
                self.width,
                cx=cx,
                cy=cy,
                half_w=half_w,
                half_h=half_h,
                device=device,
            )
            color = self.color[i].clamp(0, 1)[:, None, None].expand(-1, self.height, self.width)
            canvas = composite_soft(canvas, color, m)
        return canvas

    def extra_repr(self) -> str:
        return f"h={self.height}, w={self.width}, n={int(self.cx.numel())}"


def compile_step_demo(steps: int = 5) -> dict[str, Any]:
    """CPU smoke: fit soft boxes to a target (random). Returns loss trajectory."""
    torch.manual_seed(0)
    h, w = 32, 32
    model = SoftLayoutCompiler(h, w, n_boxes=1)
    target = torch.zeros(3, h, w)
    target[:, 8:24, 8:24] = 1.0
    opt = torch.optim.Adam(model.parameters(), lr=0.1)
    losses: list[float] = []
    for _ in range(steps):
        opt.zero_grad()
        out = model()
        loss = layout_loss(out, target)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return {"losses": losses, "improved": losses[-1] < losses[0]}
