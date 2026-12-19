"""In-process job queue for Genesis batch ops (no broker)."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Job:
    id: str
    kind: str
    payload: dict[str, Any] = field(default_factory=dict)
    status: str = "queued"  # queued|running|done|error
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class JobQueue:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}

    def enqueue(self, kind: str, payload: dict[str, Any] | None = None) -> Job:
        job = Job(id=str(uuid.uuid4()), kind=kind, payload=dict(payload or {}))
        self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def list(self, *, status: str | None = None) -> list[Job]:
        jobs = list(self._jobs.values())
        if status:
            jobs = [j for j in jobs if j.status == status]
        return sorted(jobs, key=lambda j: j.created_at)

    def run(self, job_id: str, handler: Callable[[Job], dict[str, Any]]) -> Job:
        job = self._jobs[job_id]
        job.status = "running"
        try:
            job.result = handler(job)
            job.status = "done"
        except Exception as exc:  # noqa: BLE001
            job.error = str(exc)
            job.status = "error"
        job.finished_at = time.time()
        return job
