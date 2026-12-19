"""Genesis wave 102: stable json."""

from __future__ import annotations

from utils.world.stable_json import dumps_stable, loads


def test_stable_json():
    s = dumps_stable({"b": 2, "a": 1})
    assert s == '{"a":1,"b":2}'
    assert loads(s)["a"] == 1
