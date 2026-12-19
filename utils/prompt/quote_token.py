"""Wrap a multi-word phrase in quotes for prompts."""

from __future__ import annotations


def quote_token(phrase: str) -> str:
    p = str(phrase).strip().replace('"', "")
    return f'"{p}"'
