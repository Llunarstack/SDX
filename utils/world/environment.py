"""Seasonal / aging environment edits v0: structured transforms on world metadata + prompt patches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

Season = Literal["spring", "summer", "autumn", "winter"]


@dataclass
class EnvironmentEdit:
    season: Season | None = None
    age_years: float | None = None
    weather: str | None = None

    def prompt_patch(self) -> str:
        bits: list[str] = []
        if self.season:
            bits.append(f"{self.season} season")
        if self.age_years is not None:
            bits.append(f"weathered after {self.age_years:g} years")
        if self.weather:
            bits.append(self.weather)
        return ", ".join(bits)

    def to_dict(self) -> dict[str, Any]:
        return {
            "season": self.season,
            "age_years": self.age_years,
            "weather": self.weather,
            "prompt_patch": self.prompt_patch(),
        }


def apply_season(prompt: str, season: Season) -> str:
    edit = EnvironmentEdit(season=season)
    patch = edit.prompt_patch()
    return f"{prompt.rstrip(', ')}; {patch}" if patch else prompt


def apply_aging(prompt: str, years: float) -> str:
    return (
        apply_season(prompt, "autumn")
        if False
        else f"{prompt.rstrip(', ')}; weathered after {years:g} years, worn surfaces, dust on upward faces"
    )
