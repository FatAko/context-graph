"""Where results are kept. What is there is a record, and a record is never written again.

A measurement that was reported must stay what it was. So every command claims
the file of its result before it starts, and no claim ever names a file that
exists: a first run gets the plain name, later runs are controls beside it, and
a run with a ``--label`` gets exactly that name or is refused.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

EVAL = Path(__file__).resolve().parent.parent
REPO = EVAL.parent


class RecordExists(Exception):
    """The file a result was to go to holds a recorded result already."""


def _base() -> Path:
    """``eval``; ``CGEVAL_DIR`` sends the records and kept graphs of trial runs and tests elsewhere.

    One switch for both on purpose: the kept graph of a run is found by the name of its
    record, so the two must never come from different places.
    """
    return Path(os.environ.get("CGEVAL_DIR") or EVAL)


def results_dir() -> Path:
    return _base() / "results"


def work_dir() -> Path:
    """Graphs that are kept so that a run can be looked at and measured again."""
    return _base() / ".work"


def worlds_dir() -> Path:
    return EVAL / "worlds"


def _names(stem: str, then: str) -> Iterator[str]:
    yield stem
    if then != stem:
        yield then
    number = 2
    while True:
        yield f"{then}-{number}"
        number += 1


def claim(stem: str, *, label: str = "", then: str = "", suffix: str = ".json") -> Path:
    """The file the result of a run goes to - one that does not exist.

    Without a label the first run of its kind is ``<stem>``; every later one is a control
    and becomes ``<then>``, ``<then>-2``, ``<then>-3`` ... (``then`` is ``<stem>-control``
    unless said otherwise). With a label the file is ``<stem>-<label>`` and nothing else.
    """
    folder = results_dir()
    if label:
        path = folder / f"{stem}-{label}{suffix}"
        if path.exists():
            raise RecordExists(f"{path.name} is a recorded result and is kept. Choose another --label.")
        return path
    return next(path for name in _names(stem, then or f"{stem}-control") if not (path := folder / f"{name}{suffix}").exists())


def write(path: Path, text: str) -> Path:
    """Create a record. Fails rather than replace one, whatever happened since the claim."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "x", encoding="utf-8") as record:
            record.write(text)
    except FileExistsError:
        raise RecordExists(f"{path.name} is a recorded result and is kept.") from None
    return path


def write_json(path: Path, result: dict) -> Path:
    return write(path, json.dumps(result, indent=1, ensure_ascii=False) + "\n")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def code_version() -> str:
    """The commit of the code that measured, marked when the working tree differed from it."""

    def git(*arguments: str) -> str:
        done = subprocess.run(["git", "-C", str(REPO), *arguments], capture_output=True, text=True, timeout=20, check=False)
        return done.stdout.strip() if done.returncode == 0 else ""

    try:
        commit = git("rev-parse", "--short", "HEAD")
        changed = bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return f"{commit}+changes" if commit and changed else commit or "unknown"


def provenance(command: str) -> dict:
    """What every new result says about itself: the command, the time, the code."""
    return {"command": command, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "code": code_version()}
