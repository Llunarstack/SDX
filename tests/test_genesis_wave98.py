"""Genesis wave 98: ring buffer."""

from __future__ import annotations

from utils.world.ring_buffer import RingBuffer


def test_ring():
    r = RingBuffer[int](capacity=3)
    for i in range(5):
        r.push(i)
    assert r.items() == [2, 3, 4]
