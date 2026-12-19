"""Interactive relighting helpers v0: estimate simple shading deltas from a light direction.

Not a neural relighter — applies a directional luminance multiply as a stand-in until
a material/lighting field exists in the .sdx project.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image


def directional_relight(
    image: Image.Image,
    *,
    azimuth_deg: float = 45.0,
    elevation_deg: float = 35.0,
    strength: float = 0.35,
) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(1, w - 1)) * 2 - 1
    ny = (yy / max(1, h - 1)) * 2 - 1
    # Fake normals from a dome
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    lx = math.cos(el) * math.cos(az)
    ly = math.cos(el) * math.sin(az)
    lz = math.sin(el)
    ndotl = (nx * lx + ny * ly + nz * lz).clip(0.0, 1.0)
    shade = 1.0 + strength * (ndotl[..., None] - 0.5) * 2.0
    out = np.clip(arr * shade, 0.0, 1.0)
    return Image.fromarray((out * 255.0).astype(np.uint8), mode="RGB")
