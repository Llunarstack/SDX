"""Generation transactions: protect properties, verify, commit or roll back."""

from __future__ import annotations

import json
import uuid
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from utils.world.schema import SCHEMA_WORLD_V0

_STATUSES = frozenset({"open", "verified", "failed", "committed", "rolled_back"})


class TransactionError(RuntimeError):
    """Invalid transaction state transition or verification failure."""


@dataclass
class GenerationTransaction:
    target: str
    operation: str
    payload: dict[str, Any] = field(default_factory=dict)
    protected: list[str] = field(default_factory=list)
    expected_effects: list[str] = field(default_factory=list)
    id: str = field(default_factory=lambda: f"tx_{uuid.uuid4().hex[:10]}")
    status: str = "open"
    verification: dict[str, Any] | None = None
    rollback: dict[str, Any] | None = None
    snapshot: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["schema"] = SCHEMA_WORLD_V0
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GenerationTransaction:
        status = str(d.get("status") or "open")
        if status not in _STATUSES:
            raise ValueError(f"unknown status {status!r}")
        return cls(
            id=str(d.get("id") or f"tx_{uuid.uuid4().hex[:10]}"),
            target=str(d.get("target") or ""),
            operation=str(d.get("operation") or ""),
            payload=dict(d.get("payload") or {}),
            protected=[str(x) for x in (d.get("protected") or [])],
            expected_effects=[str(x) for x in (d.get("expected_effects") or [])],
            status=status,
            verification=(dict(d["verification"]) if isinstance(d.get("verification"), dict) else None),
            rollback=(dict(d["rollback"]) if isinstance(d.get("rollback"), dict) else None),
            snapshot=(dict(d["snapshot"]) if isinstance(d.get("snapshot"), dict) else None),
        )

    def begin(self, snapshot: dict[str, Any]) -> None:
        if self.status != "open" or self.snapshot is not None:
            raise TransactionError(f"cannot begin from status={self.status}")
        if not self.target or not self.operation:
            raise TransactionError("target and operation are required")
        if set(self.protected) - snapshot.keys():
            raise TransactionError("protected properties missing from snapshot")
        self.snapshot = deepcopy(snapshot)
        self.rollback = {"snapshot": deepcopy(snapshot)}

    def verify(
        self, *, ok: bool, details: dict[str, Any] | None = None, candidate: dict[str, Any] | None = None
    ) -> None:
        if self.snapshot is None or self.status not in {"open", "failed", "verified"}:
            raise TransactionError(f"cannot verify from status={self.status}")
        changed = [
            key
            for key in self.protected
            if candidate is None or key not in candidate or candidate[key] != self.snapshot[key]
        ]
        ok = ok is True and not changed
        self.verification = {**(details or {}), "changed_protected": changed, "ok": ok}
        self.status = "verified" if ok else "failed"

    def commit(self) -> None:
        if (
            self.status != "verified"
            or self.snapshot is None
            or not self.verification
            or self.verification.get("ok") is not True
        ):
            raise TransactionError("commit requires status=verified")
        self.status = "committed"

    def roll_back(self) -> dict[str, Any]:
        if self.status in {"committed", "rolled_back"}:
            raise TransactionError(f"cannot roll back from status={self.status}")
        if self.rollback is None or "snapshot" not in self.rollback:
            raise TransactionError("no rollback snapshot")
        self.status = "rolled_back"
        return deepcopy(self.rollback["snapshot"])


class TransactionStore:
    """Append-only JSONL history under a project ``history/`` directory."""

    def __init__(self, history_dir: str | Path) -> None:
        self.dir = Path(history_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "transactions.jsonl"

    def append(self, tx: GenerationTransaction) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(tx.to_dict(), ensure_ascii=False) + "\n")

    def load_all(self) -> list[GenerationTransaction]:
        if not self.path.is_file():
            return []
        out: list[GenerationTransaction] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            out.append(GenerationTransaction.from_dict(json.loads(line)))
        return out
