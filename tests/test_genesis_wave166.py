"""Genesis wave 166: seeded noise image."""

from __future__ import annotations

from utils.generation.seed_noise import noise_image


def test_noise_image_deterministic():
    a = noise_image(16, 16, seed=42)
    b = noise_image(16, 16, seed=42)
    c = noise_image(16, 16, seed=43)
    assert a.tobytes() == b.tobytes()
    assert a.tobytes() != c.tobytes()
