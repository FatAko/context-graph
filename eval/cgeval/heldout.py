"""Held-out halves: measured, counted, never shown.

A set that nothing was tuned on is worth only as much as the certainty that
nobody looked at it - no person, and no model that works on the code. Three
things keep it that way:

* ``Sealed`` wraps what must not be read. It prints as a placeholder in every
  message, log line and failed assertion; only ``open`` hands the content out,
  and only the code that measures calls it.
* At rest a held-out half is stored encoded (``seal``), so that it is not legible
  in the file, in a diff or in a search result.
* Every evaluation of a held-out half is entered in the ledger with its number.
  A half that was evaluated five times is not unseen any more, and the ledger
  says so.
"""

from __future__ import annotations

import base64
import json
import time

from .records import code_version, results_dir

LEDGER = "held-out.jsonl"


class Sealed[T]:
    """Something that is measured but never shown."""

    __slots__ = ("_content",)

    def __init__(self, content: T):
        self._content = content

    def open(self) -> T:
        """The content - for the code that measures, never for a message."""
        return self._content

    def __repr__(self) -> str:
        return "<held out>"


def seal(items: list[dict]) -> str:
    """Items as one line that nobody reads by accident. This hides, it does not protect."""
    return base64.b64encode(json.dumps(items, ensure_ascii=False).encode("utf-8")).decode("ascii")


def unseal(text: str) -> list[Sealed[dict]]:
    return [Sealed(item) for item in json.loads(base64.b64decode(text).decode("utf-8"))]


def evaluations(name: str) -> int:
    """How often the held-out half of a set has been evaluated according to the ledger."""
    path = results_dir() / LEDGER
    if not path.is_file():
        return 0
    lines = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return sum(entry["set"] == name for entry in lines)


def count_evaluation(name: str, run: str, *, earlier: int = 0) -> int:
    """Enter an evaluation of a held-out half in the ledger and return its number.

    ``earlier`` counts evaluations that are on record elsewhere, from before the ledger existed.
    """
    number = earlier + evaluations(name) + 1
    entry = {"set": name, "evaluation": number, "run": run, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "code": code_version()}
    path = results_dir() / LEDGER
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as ledger:  # the one record that grows: entries are added, never changed
        ledger.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return number
