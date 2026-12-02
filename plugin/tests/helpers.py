"""Shared building blocks for tests: a small world in files and in a store."""

from __future__ import annotations

import json
import sqlite3
import textwrap
import time
from collections.abc import Callable
from pathlib import Path

from contextgraph import paths
from contextgraph.constants import ROOT_ID, ROOT_NAME, ROOT_TYPE
from contextgraph.llm import Llm

#: The layout ContextGraph 1.0 created. Migration tests start from it, whatever the layout is today.
SCHEMA_V1 = (Path(__file__).parent / "data" / "graph-v1.sql").read_text(encoding="utf-8")

SCAFFOLD = """
version: 1
nodes:
  - id: northstar
    name: Northstar Platform
    type: project
    aliases: [Northstar, NSP]
    description: >
      Build and operate the Northstar order platform.
    children:
      - {id: initiatives, name: Initiatives, type: area}
      - {id: decisions,   name: Decisions,   type: area}
      - {id: team,        name: Team,        type: area}
      - {id: glossary,    name: Glossary,    type: area}
"""

ONTOLOGY = """
version: 1

types:
  project:
    description: A whole endeavor.
    scaffold_only: true
  area:
    description: Organizing node in the scaffold.
    scaffold_only: true
  initiative:
    description: Strategic block made of several epics (I1 to I7).
    anchor: [initiatives]
    id_pattern: "I\\\\d+"
  epic:
    description: Larger work package with a plan ID, runs weeks to months.
    use_when: It has a plan ID like S2.1A or is explicitly called an epic.
    not_when: Tickets with a ticket number but no plan ID are stories.
    parents: [initiative]
    anchor: [initiatives]
    id_pattern: "S\\\\d+(\\\\.\\\\d+)*[A-Z]?"
    examples:
      - "We're starting the epic order import (S2.1A)."
  story:
    description: Single ticket below an epic.
    parents: [epic]
    anchor: [initiatives]
  adr:
    description: Binding architecture decision with rationale.
    not_when: Undecided ideas are proposals, not ADRs.
    anchor: [decisions]
    id_pattern: "ADR-\\\\d{4}"
  person:
    description: A human working on the project.
    anchor: [team]
  term:
    description: Domain term or abbreviation with a meaning.
    anchor: [glossary]
    glossary: true

aspects:
  Status:
    description: Lifecycle state.
    cardinality: single
    value_type: status
    views: [Jira, Plan]
    applies_to: [initiative, epic, story]
  Owner:
    description: Responsible person.
    cardinality: single
    value_type: reference
    edge: OWNED_BY
    target: [person]
  Affects:
    description: Which work a decision affects.
    cardinality: multi
    value_type: reference
    edge: AFFECTS
    target: [epic, story]
    applies_to: [adr]
  Definition:
    description: Meaning of a term.
    cardinality: multi
    applies_to: [term]
  Indentation:
    description: Indentation style and width.
    cardinality: single
  Forbidden Library:
    description: Library that must not be used.
    cardinality: multi
  Budget:
    description: Approved budget, maintained by finance only.
    cardinality: single
    value_type: number
    protected: true
  Deadline:
    description: Date by which it must be done.
    cardinality: single
    value_type: date

edges:
  OWNED_BY: {description: "is owned by", reverse: "owns"}
  AFFECTS:  {description: "affects",     reverse: "is affected by"}

lifecycle:
  done: [done, closed, resolved, accepted]
  in_progress: [in progress, in arbeit]
"""

SETTINGS = """
version: 1
provider: auto
capture: true
free_aspects: allow_marked
focus_mode: soft
injection:
  max_statements: 10
  min_relevance: 0.35
"""


def write_graph(
    name: str = "northstar",
    *,
    scaffold: str = SCAFFOLD,
    ontology: str = ONTOLOGY,
    settings: str | None = SETTINGS,
    guide: str | None = None,
) -> Path:
    """Write a graph folder into the current ``CG_HOME`` and return it."""
    folder = paths.graph_dir(name)
    (folder / "data").mkdir(parents=True, exist_ok=True)
    (folder / "scaffold.yaml").write_text(textwrap.dedent(scaffold).lstrip(), encoding="utf-8")
    (folder / "ontology.yaml").write_text(textwrap.dedent(ontology).lstrip(), encoding="utf-8")
    if settings is not None:
        (folder / "settings.yaml").write_text(textwrap.dedent(settings).lstrip(), encoding="utf-8")
    if guide is not None:
        (folder / "guide.md").write_text(guide, encoding="utf-8")
    return folder


def edit(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{old!r} not found in {path.name}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def version_1_file(path: Path) -> sqlite3.Connection:
    """A graph database exactly as ContextGraph 1.0 left it: the first layout, the root node, no version number.

    Returns the open connection so that a test can add the rows it needs; close it before opening a store.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, isolation_level=None)
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript(SCHEMA_V1)
    db.execute(
        "INSERT INTO node(id, name, key, type, parent, scaffold, created_at) VALUES(?,?,?,?,NULL,1,?)",
        (ROOT_ID, ROOT_NAME, ROOT_NAME.lower(), ROOT_TYPE, time.time()),
    )
    return db


class ScriptedLlm(Llm):
    """An ``Llm`` whose CLI is replaced by a function ``answer(prompt, system) -> str``.

    Everything else - caching, retries, JSON parsing - is the real code. Calls
    are recorded as ``(command, prompt, environment)``.
    """

    def __init__(self, answer: Callable[[str, str], str], tmp_path: Path, **kwargs):
        self.seen: list[tuple[list[str], str, dict[str, str]]] = []

        def runner(command, prompt, environment, timeout):
            self.seen.append((command, prompt, environment))
            system = command[command.index("--system-prompt") + 1]
            text = answer(prompt, system)
            return 0, json.dumps({"type": "result", "is_error": False, "result": text, "total_cost_usd": 0.001}), ""

        super().__init__(runner=runner, cache_dir=tmp_path / "llm-cache", sleep=lambda seconds: None, **kwargs)

    @property
    def prompts(self) -> list[str]:
        return [prompt for _, prompt, _ in self.seen]
