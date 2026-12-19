"""Fixed-capacity ring buffer for recent genesis events."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

T = TypeVar("T")


@dataclass
class RingBuffer(Generic[T]):
    capacity: int
    _data: deque[T] = field(init=False)

    def __post_init__(self) -> None:
        self._data = deque(maxlen=max(1, self.capacity))

    def push(self, item: T) -> None:
        self._data.append(item)

    def items(self) -> list[T]:
        return list(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def to_dict(self) -> dict[str, Any]:
        return {"capacity": self.capacity, "items": list(self._data)}
