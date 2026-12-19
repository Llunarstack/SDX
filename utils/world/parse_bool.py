"""Parse loose boolean strings from CLI / env / manifests."""

from __future__ import annotations

_TRUE = {"1", "true", "yes", "y", "on", "t"}
_FALSE = {"0", "false", "no", "n", "off", "f", ""}


def parse_bool(value: object, *, default: bool | None = None) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        if default is None:
            raise ValueError("cannot parse None")
        return default
    s = str(value).strip().lower()
    if s in _TRUE:
        return True
    if s in _FALSE:
        return False
    if default is not None:
        return default
    raise ValueError(f"cannot parse bool from {value!r}")
