"""Genesis wave 81: rate limiter."""

from __future__ import annotations

from utils.world.rate_limit import TokenBucket


def test_token_bucket():
    b = TokenBucket(rate=10.0, capacity=2.0)
    b.updated = 0.0
    assert b.allow(1.0, now=0.0)
    assert b.allow(1.0, now=0.0)
    assert not b.allow(1.0, now=0.0)
    assert b.allow(1.0, now=1.0)  # refill
