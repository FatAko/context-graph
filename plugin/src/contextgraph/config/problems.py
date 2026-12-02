"""Validation problems: every message names file, line and field."""

from __future__ import annotations

from dataclasses import dataclass

from ..errors import ContextGraphError

Path_ = tuple[str | int, ...]


def field_name(path: Path_) -> str:
    """``("types", "epic", "parents", 0)`` -> ``types.epic.parents[0]``."""
    out = ""
    for part in path:
        if isinstance(part, int):
            out += f"[{part}]"
        else:
            out += f".{part}" if out else str(part)
    return out


@dataclass(frozen=True, slots=True)
class Problem:
    file: str
    line: int
    field: str
    message: str

    def __str__(self) -> str:
        where = f"{self.file}:{self.line}" if self.line else self.file
        return f"{where}: {self.field}: {self.message}" if self.field else f"{where}: {self.message}"


class ConfigError(ContextGraphError):
    """One or more files are invalid. Nothing was changed; the last valid state stays active."""

    def __init__(self, problems: list[Problem]):
        self.problems = list(problems)
        super().__init__("\n".join(str(p) for p in self.problems) or "invalid configuration")
