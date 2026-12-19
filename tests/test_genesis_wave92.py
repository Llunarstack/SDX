"""Genesis wave 92: env flags."""

from __future__ import annotations

from utils.world.env_flags import flag, int_env


def test_env_flags(monkeypatch):
    monkeypatch.delenv("SDX_GENESIS_X", raising=False)
    assert flag("SDX_GENESIS_X") is False
    monkeypatch.setenv("SDX_GENESIS_X", "true")
    assert flag("SDX_GENESIS_X") is True
    monkeypatch.setenv("SDX_GENESIS_N", "12")
    assert int_env("SDX_GENESIS_N", 0) == 12
    assert int_env("SDX_GENESIS_MISSING", 7) == 7
