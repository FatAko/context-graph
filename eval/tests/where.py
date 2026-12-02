"""Where the repository keeps what the tests read. Nothing writes there."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
#: The measurements the repository records.
RECORDED = REPO / "eval" / "results"
WORLDS = REPO / "eval" / "worlds"
README = REPO / "eval" / "README.md"
PAPER = REPO / "paper"
