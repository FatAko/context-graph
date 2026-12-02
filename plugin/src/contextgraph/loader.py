"""A JSONL loader: structured data into a graph without any model.

One JSON object per line. Three kinds of records::

    {"type": "node", "name": "S2.1A Order import", "node_type": "epic", "parent": "I2", "aliases": ["Order import"]}
    {"type": "document", "key": "docs/deploy.md", "text": "# Deploy ...", "node": "S2.1A"}
    {"type": "statement", "node": ["I2", "S2.1A"], "aspect": "Status (Jira)", "value": "In Progress",
     "text": "S2.1A is in progress.", "kind": "fact", "source": "human", "author": "jira", "time": "2026-11-30T10:00:00Z"}

Nodes are loaded first, then documents, then statements, whatever the order in
the file. Statements go through the same write path as everything else, so
placement, aspect rules, the slot check and human-beats-agent all apply.
``source`` defaults to ``human``: a loader is how authoritative data arrives.
"""

from __future__ import annotations

import json
from pathlib import Path

from .constants import SOURCE_HUMAN, SOURCES
from .documents import write_document
from .errors import ContextGraphError, Invalid, NotFound
from .graph import Graph
from .placement import NodeRef
from .text import as_text, parse_time
from .writer import Proposal

_ORDER = {"node": 0, "document": 1, "statement": 2}
_MAX_ERRORS = 30


def load_jsonl(graph: Graph, path: str | Path) -> dict:
    """Load a ``.jsonl`` file, or every ``.jsonl`` file in a folder. Returns a tally."""
    source = Path(path).expanduser()
    files = sorted(source.glob("*.jsonl")) if source.is_dir() else [source]
    if not files or not all(f.is_file() for f in files):
        raise NotFound(f"no JSONL file at {path}")
    tally = {"nodes": 0, "documents": 0, "statements": 0, "merged": 0, "superseded": 0, "conflicts": 0, "rejected": 0, "refused": 0, "errors": []}
    records: list[tuple[int, str, int, dict]] = []
    for file in files:
        for number, line in enumerate(_lines(file), 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError as error:
                _error(tally, file, number, error)
                continue
            kind = record.get("type") if isinstance(record, dict) else None
            if kind not in _ORDER:
                _error(tally, file, number, f"unknown record type {kind!r}")
                continue
            records.append((_ORDER[kind], file.name, number, record))
    records.sort(key=lambda r: r[0])
    for _, file_name, number, record in _parents_first(graph, records):
        try:
            _load_record(graph, record, tally)
        except ContextGraphError as error:
            _error(tally, file_name, number, error)
    graph.store.log("loaded", {key: value for key, value in tally.items() if key != "errors"})
    return tally


def _parents_first(graph: Graph, records: list[tuple[int, str, int, dict]]) -> list[tuple[int, str, int, dict]]:
    """Order node records so that a node comes after the parent it names, wherever both stand in the file."""
    nodes = [r for r in records if r[3]["type"] == "node"]
    others = [r for r in records if r[3]["type"] != "node"]
    names = {as_text(r[3].get("name")) for r in nodes}
    ordered: list[tuple[int, str, int, dict]] = []
    placed: set[str] = set()
    waiting = nodes
    while waiting:
        ready = [
            r
            for r in waiting
            if not as_text(r[3].get("parent"))
            or not any(_names(parent=as_text(r[3].get("parent")), name=name) for name in names - placed - {as_text(r[3].get("name"))})
        ]
        if not ready:  # a cycle or a parent that is not in the file: load as they come
            ready = waiting
        ordered += ready
        placed.update(as_text(r[3].get("name")) for r in ready)
        waiting = [r for r in waiting if r not in ready]
    return ordered + others


def _names(*, parent: str, name: str) -> bool:
    """Does a parent reference mean the node of this name? ("I2" means "I2 Logistics".)"""
    parent_words, name_words = parent.lower().split(), name.lower().split()
    return bool(parent_words) and name_words[: len(parent_words)] == parent_words


def _lines(file: Path) -> list[str]:
    """A file that cannot be read is the caller's mistake, not a defect of the loader."""
    try:
        return file.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise Invalid(f"cannot read {file}: {error}") from None


def _error(tally: dict, file: object, line: int, error: object) -> None:
    if len(tally["errors"]) < _MAX_ERRORS:
        tally["errors"].append(f"{getattr(file, 'name', file)}:{line}: {error}")


def _load_record(graph: Graph, record: dict, tally: dict) -> None:
    kind = record["type"]
    focus = graph.default_focus()
    if kind == "node":
        name = as_text(record.get("name"))
        if not name:
            raise Invalid("a node needs a name")
        placer = graph.placer
        resolution = placer.resolve(
            NodeRef((name,), as_text(record.get("node_type")).lower() or None, as_text(record.get("parent")) or None),
            focus=focus,
        )
        if resolution.type is None:
            raise Invalid(resolution.error or "node could not be placed")
        node = placer.commit(resolution)
        aliases = [as_text(a) for a in record.get("aliases") or [] if as_text(a)]
        if aliases:
            graph.store.update_node(node.id, aliases=[*node.aliases, *aliases])
        tally["nodes"] += int(resolution.created)
    elif kind == "document":
        written = write_document(
            graph,
            as_text(record.get("key")),
            as_text(record.get("text")),
            node=as_text(record.get("node")),
            title=as_text(record.get("title")),
            author=as_text(record.get("author")),
        )
        tally["documents"] += int(written.new_version)
    else:
        source = as_text(record.get("source")).lower() or SOURCE_HUMAN
        if source not in SOURCES:
            raise Invalid(f"unknown source {source!r}")
        proposal = Proposal.from_raw({**record, "type": record.get("node_type")})
        result = graph.writer.write(
            proposal,
            source=source,
            author=as_text(record.get("author")),
            focus=focus,
            created_at=parse_time(record.get("time")),
            document=as_text(record.get("document")),
        )
        if result.outcome == "refused":
            tally["refused"] += 1
            raise Invalid(result.reason)
        tally["statements"] += 1
        if result.outcome in ("merged", "superseded", "rejected"):
            tally[result.outcome] += 1
        elif result.outcome == "conflict":
            tally["conflicts"] += 1
