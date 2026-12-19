"""Genesis wave 181: run lock."""

from __future__ import annotations

from pathlib import Path

from utils.world.run_lock import RunLock


def test_run_lock(tmp_path: Path):
    lock_path = tmp_path / "job.lock"
    with RunLock(lock_path) as lock:
        assert lock.acquired
        assert not RunLock(lock_path).acquire()
    assert RunLock(lock_path).acquire()
