"""Genesis wave 68: job queue, batch look."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from utils.generation.batch_look import batch_look
from utils.world.job_queue import JobQueue


def test_queue_and_batch_look(tmp_path: Path):
    q = JobQueue()
    job = q.enqueue("look", {"name": "sepia"})
    assert job.status == "queued"

    def handler(j):
        return {"ok": True, "kind": j.kind}

    done = q.run(job.id, handler)
    assert done.status == "done" and done.result["ok"]

    src = tmp_path / "a.png"
    Image.new("RGB", (12, 12), (100, 80, 60)).save(src)
    written = batch_look([src], tmp_path / "out", name="sepia")
    assert written and written[0].is_file()
