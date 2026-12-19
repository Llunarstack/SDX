"""Genesis wave 193: env flags."""

from __future__ import annotations

import os

from utils.world.env_flags import env_bool, env_float, env_int


def test_env_flags(monkeypatch):
    monkeypatch.setenv("SDX_FLAG", "yes")
    monkeypatch.setenv("SDX_N", "7")
    monkeypatch.setenv("SDX_F", "1.5")
    assert env_bool("SDX_FLAG") is True
    assert env_int("SDX_N") == 7
    assert env_float("SDX_F") == 1.5
    assert env_bool("SDX_MISSING", False) is False
    os.environ.pop("SDX_FLAG", None)
