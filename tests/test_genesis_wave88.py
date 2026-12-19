"""Genesis wave 88: idempotency key."""

from __future__ import annotations

from utils.world.idempotency import idempotency_key


def test_idempotency():
    a = idempotency_key("look", {"name": "sepia", "src": "a.png"})
    b = idempotency_key("look", {"name": "sepia", "src": "a.png"})
    c = idempotency_key("look", {"name": "cinema", "src": "a.png"})
    assert a == b and a != c and len(a) == 32
