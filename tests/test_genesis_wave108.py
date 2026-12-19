"""Genesis wave 108: version stamp."""

from __future__ import annotations

from utils.world.version_stamp import GENESIS_TOOLKIT_VERSION, toolkit_stamp


def test_stamp():
    s = toolkit_stamp(wave=108)
    assert s["genesis_toolkit"] == GENESIS_TOOLKIT_VERSION
    assert s["wave"] == 108
