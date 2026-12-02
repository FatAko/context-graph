"""GraphStore on SQLite: WAL mode, FTS5 full text, exact in-memory vectors.

The database is the single source of truth. Three things are derived from it
and kept in step by this module only:

* the full-text tables, which hold *active* statements and current sections,
* the in-memory vector indexes, likewise,
* the in-memory node tree (ids, names, aliases, parents) that makes chains,
  subtrees and name lookups free of SQL.

After a rollback all derived state is rebuilt from the database.

Because two of the three live in memory, a file belongs to one store at a time:
a lock beside it keeps every other process out while it is open.

The file carries the version of its layout (``PRAGMA user_version``). Every
change to a table raises ``SCHEMA_VERSION`` and adds the step that brings the
previous layout up to it; ``_SCHEMA`` always describes the current one.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
from collections import deque
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import fields
from itertools import combinations
from pathlib import Path
from typing import TextIO

import numpy as np

from ..constants import (
    ROOT_ID,
    ROOT_NAME,
    ROOT_TYPE,
    STATUS_ACTIVE,
    STATUSES,
)
from ..errors import NotFound
from ..model import (
    ASSESSMENT_ORDER,
    ASSESSMENTS,
    OUTCOME_ALL_HOLD,
    OUTCOME_MERGED,
    OUTCOME_WINNER,
    OUTCOMES,
    REFERENCE_KEY_SEPARATOR,
    VERDICT_COMPATIBLE,
    AspectUse,
    Capture,
    CheckedPair,
    Conflict,
    Document,
    Edge,
    Hit,
    Neighborhood,
    Node,
    Section,
    Statement,
    StatementDraft,
    StatusChange,
    aspect_label,
    reference_key,
)
from ..text import fts_terms, is_valid_id, match_key, norm, tokens
from .base import HIERARCHY_EDGE, Direction, GraphStore, StoreError
from .vectors import VectorIndex, as_stored, from_blob, to_blob

log = logging.getLogger("contextgraph.store")

#: The layout this code reads and writes. A file of an older version is migrated when it
#: is opened, a newer one is refused.
SCHEMA_VERSION = 6

#: Terms that occur in more statements than this are dropped from full-text
#: queries when rarer terms remain: they cost time and carry no signal.
COMMON_TERM_DOCS = 2000

#: The lock that says "this graph file is in use" lies beside the file under this suffix.
_LOCK_SUFFIX = ".lock"
#: What SQLite takes for "no LIMIT".
_NO_LIMIT = -1
#: So many values go into one ``IN (...)``.
_CHUNK = 500
#: The journal keeps the newest so many entries of each kind, and looks after every so many
#: entries whether a kind has outgrown that.
_JOURNAL_KEEP = 5000
_JOURNAL_TRIM_EVERY = 500
#: ``aspect_usage`` shows this many values per aspect.
_EXAMPLE_VALUES = 3

_SCHEMA = """
CREATE TABLE IF NOT EXISTS node(
  rowid INTEGER PRIMARY KEY,
  id TEXT NOT NULL UNIQUE,
  name TEXT NOT NULL,
  key TEXT NOT NULL,
  type TEXT NOT NULL,
  parent INTEGER REFERENCES node(rowid),
  description TEXT NOT NULL DEFAULT '',
  scaffold INTEGER NOT NULL DEFAULT 0,
  unassigned INTEGER NOT NULL DEFAULT 0,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS node_parent ON node(parent);

CREATE TABLE IF NOT EXISTS alias(
  key TEXT NOT NULL,
  node INTEGER NOT NULL REFERENCES node(rowid),
  alias TEXT NOT NULL,
  PRIMARY KEY(key, node)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS statement(
  id INTEGER PRIMARY KEY,
  node INTEGER NOT NULL REFERENCES node(rowid),
  aspect TEXT NOT NULL,
  aspect_key TEXT NOT NULL,
  view TEXT NOT NULL DEFAULT '',
  view_key TEXT NOT NULL DEFAULT '',
  value TEXT NOT NULL,
  value_key TEXT NOT NULL,
  text TEXT NOT NULL,
  kind TEXT NOT NULL,
  modality TEXT NOT NULL,
  activity TEXT NOT NULL,
  polarity TEXT NOT NULL DEFAULT '+',
  revision INTEGER NOT NULL DEFAULT 0,
  cardinality TEXT NOT NULL,
  free_aspect INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'active',
  replaced_by INTEGER,
  source TEXT NOT NULL,
  author TEXT NOT NULL DEFAULT '',
  session TEXT NOT NULL DEFAULT '',
  document TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  vector BLOB
);
CREATE INDEX IF NOT EXISTS statement_slot ON statement(node, aspect_key, view_key, status);
CREATE INDEX IF NOT EXISTS statement_status ON statement(status);
CREATE INDEX IF NOT EXISTS statement_unembedded ON statement(id) WHERE vector IS NULL;

CREATE VIRTUAL TABLE IF NOT EXISTS statement_fts
  USING fts5(text, context, tokenize="unicode61 remove_diacritics 0");
CREATE VIRTUAL TABLE IF NOT EXISTS statement_vocab USING fts5vocab(statement_fts, 'row');

CREATE TABLE IF NOT EXISTS history(
  id INTEGER PRIMARY KEY,
  statement INTEGER NOT NULL,
  at REAL NOT NULL,
  old_status TEXT NOT NULL,
  status TEXT NOT NULL,
  replaced_by INTEGER,
  changed_by TEXT NOT NULL DEFAULT '',
  reason TEXT NOT NULL DEFAULT '',
  caused_by INTEGER,
  conflict INTEGER
);
CREATE INDEX IF NOT EXISTS history_statement ON history(statement);

CREATE TABLE IF NOT EXISTS edge(
  id INTEGER PRIMARY KEY,
  source INTEGER NOT NULL REFERENCES node(rowid),
  type TEXT NOT NULL,
  target INTEGER NOT NULL REFERENCES node(rowid),
  statement INTEGER NOT NULL,
  active INTEGER NOT NULL DEFAULT 1,
  UNIQUE(source, type, target, statement)
);
CREATE INDEX IF NOT EXISTS edge_source ON edge(source, active);
CREATE INDEX IF NOT EXISTS edge_target ON edge(target, active);
CREATE INDEX IF NOT EXISTS edge_statement ON edge(statement);

CREATE TABLE IF NOT EXISTS document(
  rowid INTEGER PRIMARY KEY,
  key TEXT NOT NULL UNIQUE,
  title TEXT NOT NULL,
  node INTEGER REFERENCES node(rowid),
  text TEXT NOT NULL,
  digest TEXT NOT NULL,
  version INTEGER NOT NULL DEFAULT 1,
  author TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS document_node ON document(node);

CREATE TABLE IF NOT EXISTS document_version(
  document INTEGER NOT NULL REFERENCES document(rowid),
  version INTEGER NOT NULL,
  title TEXT NOT NULL,
  text TEXT NOT NULL,
  digest TEXT NOT NULL,
  author TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  PRIMARY KEY(document, version)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS section(
  id INTEGER PRIMARY KEY,
  document INTEGER NOT NULL REFERENCES document(rowid),
  idx INTEGER NOT NULL,
  heading TEXT NOT NULL,
  text TEXT NOT NULL,
  vector BLOB
);
CREATE INDEX IF NOT EXISTS section_document ON section(document);
CREATE INDEX IF NOT EXISTS section_unembedded ON section(id) WHERE vector IS NULL;

CREATE VIRTUAL TABLE IF NOT EXISTS section_fts
  USING fts5(text, context, tokenize="unicode61 remove_diacritics 0");

CREATE TABLE IF NOT EXISTS conflict(
  id INTEGER PRIMARY KEY,
  kind TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'open',
  note TEXT NOT NULL DEFAULT '',
  winner INTEGER,
  created_at REAL NOT NULL,
  resolved_at REAL,
  assessment TEXT NOT NULL DEFAULT '',
  outcome TEXT NOT NULL DEFAULT '',
  decided_by TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS conflict_open ON conflict(id) WHERE status='open';
CREATE TABLE IF NOT EXISTS conflict_statement(
  conflict INTEGER NOT NULL REFERENCES conflict(id),
  statement INTEGER NOT NULL,
  PRIMARY KEY(conflict, statement)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS conflict_statement_statement ON conflict_statement(statement);

CREATE TABLE IF NOT EXISTS capture_queue(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  text TEXT NOT NULL,
  author TEXT NOT NULL DEFAULT '',
  session TEXT NOT NULL DEFAULT '',
  focus TEXT NOT NULL DEFAULT '',
  said_at REAL NOT NULL,
  routing TEXT NOT NULL DEFAULT '{}',
  attempts INTEGER NOT NULL DEFAULT 0,
  last_error TEXT NOT NULL DEFAULT '',
  parked INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS check_queue(
  statement INTEGER PRIMARY KEY,
  queued_at REAL NOT NULL,
  attempts INTEGER NOT NULL DEFAULT 0,
  last_error TEXT NOT NULL DEFAULT '',
  parked INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS checked_pair(
  a INTEGER NOT NULL,
  b INTEGER NOT NULL,
  verdict TEXT NOT NULL,
  judged_by TEXT NOT NULL DEFAULT '',
  at REAL NOT NULL DEFAULT 0,
  PRIMARY KEY(a, b)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS checked_pair_b ON checked_pair(b);

CREATE TABLE IF NOT EXISTS journal(id INTEGER PRIMARY KEY, at REAL NOT NULL, kind TEXT NOT NULL, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID;
"""


def _index_what_has_no_vector(db: sqlite3.Connection) -> None:
    """To version 2: which statements and sections lack a vector is asked every few seconds;
    the answer must not cost a walk over all that have one."""
    db.execute("CREATE INDEX statement_unembedded ON statement(id) WHERE vector IS NULL")
    db.execute("CREATE INDEX section_unembedded ON section(id) WHERE vector IS NULL")


def _keep_a_history(db: sqlite3.Connection) -> None:
    """To version 3: every status change gets an entry that stays. What changed before has none -
    the statement still says what it became and through which statement, not when, by whom or why."""
    db.execute(
        "CREATE TABLE history(id INTEGER PRIMARY KEY, statement INTEGER NOT NULL, at REAL NOT NULL, "
        "old_status TEXT NOT NULL, status TEXT NOT NULL, replaced_by INTEGER, changed_by TEXT NOT NULL DEFAULT '', "
        "reason TEXT NOT NULL DEFAULT '', caused_by INTEGER, conflict INTEGER)"
    )
    db.execute("CREATE INDEX history_statement ON history(statement)")


def _queue_what_was_said(db: sqlite3.Connection) -> None:
    """To version 4: a captured prompt waits in the file, not in the memory of a process that may stop."""
    db.execute(
        "CREATE TABLE capture_queue(id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL, "
        "author TEXT NOT NULL DEFAULT '', session TEXT NOT NULL DEFAULT '', focus TEXT NOT NULL DEFAULT '', "
        "said_at REAL NOT NULL, routing TEXT NOT NULL DEFAULT '{}', attempts INTEGER NOT NULL DEFAULT 0, "
        "last_error TEXT NOT NULL DEFAULT '', parked INTEGER NOT NULL DEFAULT 0)"
    )


def _count_failed_checks(db: sqlite3.Connection) -> None:
    """To version 5: a queued check knows how often it failed and can be parked. Whatever waits
    in an older file has not failed yet, as far as anybody wrote down."""
    db.execute("ALTER TABLE check_queue ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0")
    db.execute("ALTER TABLE check_queue ADD COLUMN last_error TEXT NOT NULL DEFAULT ''")
    db.execute("ALTER TABLE check_queue ADD COLUMN parked INTEGER NOT NULL DEFAULT 0")


def _say_how_conflicts_end(db: sqlite3.Connection) -> None:
    """To version 6: a conflict carries the checker's assessment, how it ended and who decided;
    a compared pair says who judged it and when.

    How the conflicts of an older file ended is read off the only two notes the code ever
    wrote when it closed one. Every pair in an older file was judged by the checker.
    """
    for column in ("assessment", "outcome", "decided_by"):
        db.execute(f"ALTER TABLE conflict ADD COLUMN {column} TEXT NOT NULL DEFAULT ''")
    db.execute("UPDATE conflict SET outcome='settled' WHERE status='resolved' AND note LIKE 'settled by #%'")
    db.execute(
        "UPDATE conflict SET outcome='winner', decided_by=substr(note, length('decided by ') + 1) "
        "WHERE status='resolved' AND note LIKE 'decided by %'"
    )
    db.execute("UPDATE conflict SET outcome='winner' WHERE status='resolved' AND outcome='' AND winner IS NOT NULL")
    db.execute("CREATE INDEX conflict_open ON conflict(id) WHERE status='open'")
    db.execute("ALTER TABLE checked_pair ADD COLUMN judged_by TEXT NOT NULL DEFAULT ''")
    db.execute("ALTER TABLE checked_pair ADD COLUMN at REAL NOT NULL DEFAULT 0")
    db.execute("UPDATE checked_pair SET judged_by='checker'")
    db.execute("CREATE INDEX checked_pair_b ON checked_pair(b)")


#: version -> the step that turns a file of that version into the next one. A step gets
#: the connection inside the transaction of the whole migration and must not end it. What
#: a step creates is written out in it: ``_SCHEMA`` moves on, the step must not.
_MIGRATIONS: dict[int, Callable[[sqlite3.Connection], None]] = {
    1: _index_what_has_no_vector,
    2: _keep_a_history,
    3: _queue_what_was_said,
    4: _count_failed_checks,
    5: _say_how_conflicts_end,
}

#: A statement is read column by column in the order of the fields of ``Statement`` - the columns
#: bear their names - so that a row becomes a statement by position and the two cannot drift apart.
_STATEMENT_FIELDS = tuple(field.name for field in fields(Statement))
_STATEMENT_COLUMNS = ", ".join(f"s.{name}" for name in _STATEMENT_FIELDS)
#: Where a row holds something else than the field takes: the node as its row, two flags as numbers.
_NODE, _REVISION, _FREE_ASPECT = (_STATEMENT_FIELDS.index(name) for name in ("node", "revision", "free_aspect"))

#: Full-text ranking: a word found in the text counts in full, one found in the context - the
#: node, aspect and value of a statement, the title and heading of a section - for less.
_STATEMENT_RANK = "bm25(statement_fts, 1.0, 0.6)"
_SECTION_RANK = "bm25(section_fts, 1.0, 0.8)"


def _chunks(items: Sequence, size: int = _CHUNK) -> Iterator[Sequence]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _marks(count: int) -> str:
    return ",".join("?" * count)


def _searchable(*parts: str) -> str:
    """Text as it goes into the full-text index: our own normal form, space separated."""
    return " ".join(token for part in parts for token in tokens(part))


class SQLiteStore(GraphStore):
    """One graph in one SQLite file (or ``:memory:`` for tests)."""

    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        self._lock = threading.RLock()
        self._depth = 0
        self._mutations = 0
        self._held = self._claim_file()
        try:
            self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        except BaseException:
            self._release_file()
            raise
        try:
            self._prepare()
            self._load_derived_state()
        except BaseException:
            self.close()
            raise

    def _claim_file(self) -> TextIO | None:
        """One process - one store - per graph file, enforced by a lock beside it.

        The node tree and the vector indexes live in memory. A second store on the same
        file would answer from its own copy and never see what the first one writes.
        The lock is the kernel's, so it ends with the process, however that ends.
        """
        if self.path == ":memory:":
            return None
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        handle = Path(self.path).with_suffix(_LOCK_SUFFIX).open("a+", encoding="utf-8")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.seek(0)
            holder = handle.read().strip()
            handle.close()
            where = "this process" if holder == str(os.getpid()) else f"another process (pid {holder or 'unknown'})"
            raise StoreError(
                f"{self.path} is already open in {where}. One process at a time works on a graph: "
                "stop that process, or go through the service that holds it."
            ) from None
        handle.seek(0)
        handle.truncate()
        handle.write(str(os.getpid()))
        handle.flush()
        return handle

    def _release_file(self) -> None:
        if self._held is not None:
            self._held.close()
            self._held = None

    def _prepare(self) -> None:
        """Bring the file to the current layout and make sure the root node is there."""
        self._db.execute("PRAGMA busy_timeout=5000")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._bring_up_to_date()  # before anything else is written: a refused file stays untouched
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(_SCHEMA)
        self._db.execute("CREATE TEMP TABLE IF NOT EXISTS scope(node INTEGER PRIMARY KEY)")
        if self._db.execute("SELECT 1 FROM node WHERE id=?", (ROOT_ID,)).fetchone() is None:
            self._db.execute(
                "INSERT INTO node(id, name, key, type, parent, scaffold, created_at) VALUES(?,?,?,?,NULL,1,?)",
                (ROOT_ID, ROOT_NAME, match_key(ROOT_NAME), ROOT_TYPE, time.time()),
            )

    # --- versions ----------------------------------------------------------------

    def _bring_up_to_date(self) -> None:
        """A new file starts at the current version, an older one is migrated, a newer one refused.

        Every step and the new version number are written in one transaction: after a
        failure the file is exactly what it was, and the version that wrote it still opens it.
        """
        stamped = self._db.execute("PRAGMA user_version").fetchone()[0]
        if stamped == SCHEMA_VERSION:
            return
        if stamped > SCHEMA_VERSION:
            raise StoreError(
                f"{self.path} was written by a newer ContextGraph (file version {stamped}, this version reads "
                f"up to {SCHEMA_VERSION}). Update the plugin; the file was not touched."
            )
        new = not self._db.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0]
        # ContextGraph 1.0 wrote no number: a file with tables and without one is version 1.
        version = SCHEMA_VERSION if new else stamped or 1
        self._db.execute("BEGIN IMMEDIATE")
        try:
            for step in range(version, SCHEMA_VERSION):
                _MIGRATIONS[step](self._db)
            self._db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        except Exception as error:
            self._db.execute("ROLLBACK")
            log.exception("migrating %s from version %d to %d failed", self.path, version, SCHEMA_VERSION)
            raise StoreError(
                f"{self.path} could not be brought from version {version} to {SCHEMA_VERSION} "
                f"({type(error).__name__}: {error}). The file is unchanged."
            ) from error
        self._db.execute("COMMIT")

    # --- derived state -----------------------------------------------------------

    def _load_derived_state(self) -> None:
        """Rebuild the node tree and the vector indexes from the database."""
        self._nodes: dict[str, Node] = {}
        self._row_of: dict[str, int] = {}
        self._id_of: dict[int, str] = {}
        self._children: dict[str, list[str]] = {}
        self._by_key: dict[str, set[str]] = {}
        rows = self._db.execute(
            "SELECT rowid, id, name, type, parent, description, scaffold, unassigned, created_at FROM node ORDER BY rowid"
        ).fetchall()
        for rowid, node_id, *_ in rows:
            self._row_of[node_id] = rowid
            self._id_of[rowid] = node_id
        aliases: dict[int, list[str]] = {}
        for rowid, alias in self._db.execute("SELECT node, alias FROM alias ORDER BY node, alias"):
            aliases.setdefault(rowid, []).append(alias)
        for rowid, node_id, name, type_, parent, description, scaffold, unassigned, created_at in rows:
            node = Node(
                id=node_id,
                name=name,
                type=type_,
                parent=self._id_of.get(parent) if parent is not None else None,
                aliases=tuple(aliases.get(rowid, ())),
                description=description,
                scaffold=bool(scaffold),
                unassigned=bool(unassigned),
                created_at=created_at,
            )
            self._remember(node)
        self._vectors = VectorIndex()
        for statement_id, node_row, blob in self._db.execute(
            "SELECT id, node, vector FROM statement WHERE status=? AND vector IS NOT NULL", (STATUS_ACTIVE,)
        ):
            self._vectors.add(statement_id, from_blob(blob), node_row)
        self._section_vectors = VectorIndex()
        for section_id, node_row, blob in self._db.execute(
            "SELECT c.id, COALESCE(d.node, 0), c.vector FROM section c JOIN document d ON d.rowid=c.document "
            "WHERE c.vector IS NOT NULL"
        ):
            self._section_vectors.add(section_id, from_blob(blob), node_row)

    def _remember(self, node: Node) -> None:
        self._mutations += 1
        self._nodes[node.id] = node
        self._children.setdefault(node.id, [])
        if node.parent is not None:
            siblings = self._children.setdefault(node.parent, [])
            if node.id not in siblings:
                siblings.append(node.id)
        for key in self._keys_of(node):
            self._by_key.setdefault(key, set()).add(node.id)

    def _forget(self, node: Node) -> None:
        self._mutations += 1
        self._nodes.pop(node.id, None)
        if node.parent is not None and node.id in self._children.get(node.parent, ()):
            self._children[node.parent].remove(node.id)
        for key in self._keys_of(node):
            holders = self._by_key.get(key)
            if holders:
                holders.discard(node.id)
                if not holders:
                    del self._by_key[key]

    @staticmethod
    def _keys_of(node: Node) -> set[str]:
        keys = {match_key(node.name), match_key(node.id), *(match_key(a) for a in node.aliases)}
        keys.discard("")
        return keys

    def _replace(self, old: Node, new: Node) -> Node:
        self._forget(old)
        self._remember(new)
        return new

    def _row(self, node_id: str) -> int:
        try:
            return self._row_of[node_id]
        except KeyError:
            raise NotFound(f"unknown node '{node_id}'") from None

    def _rows(self, node_ids: Collection[str]) -> list[int]:
        return [self._row_of[node_id] for node_id in node_ids if node_id in self._row_of]

    # --- lifecycle ---------------------------------------------------------------

    @contextmanager
    def transaction(self) -> Iterator[None]:
        with self._lock:
            depth, mutations = self._depth, self._mutations
            self._db.execute("BEGIN IMMEDIATE" if depth == 0 else f"SAVEPOINT level{depth}")
            self._depth += 1
            try:
                yield
            except BaseException:
                self._depth -= 1
                if depth == 0:
                    self._db.execute("ROLLBACK")
                else:
                    self._db.execute(f"ROLLBACK TO level{depth}")
                    self._db.execute(f"RELEASE level{depth}")
                if self._mutations != mutations:
                    # The in-memory views saw writes that no longer exist.
                    self._load_derived_state()
                raise
            else:
                self._depth -= 1
                self._db.execute("COMMIT" if depth == 0 else f"RELEASE level{depth}")

    def close(self) -> None:
        with self._lock:
            self._db.close()
            self._release_file()

    # --- nodes -------------------------------------------------------------------

    def get_node(self, node_id: str) -> Node | None:
        with self._lock:
            return self._nodes.get(node_id)

    def find_nodes(
        self,
        *,
        name: str | None = None,
        alias: str | None = None,
        pattern: str | None = None,
        type: str | None = None,
        limit: int = 50,
    ) -> list[Node]:
        with self._lock:
            pool: list[Node] | None = None
            if name is not None:
                key = match_key(name)
                pool = [n for n in self._nodes_by_key(key) if match_key(n.name) == key]
            if alias is not None:
                key = match_key(alias)
                source = self._nodes_by_key(key) if pool is None else pool
                pool = [n for n in source if key in {match_key(a) for a in n.aliases}]
            if pool is None:
                pool = list(self._nodes.values())
            if pattern is not None:
                try:
                    regex = re.compile(pattern, re.IGNORECASE)
                except re.error as error:
                    raise StoreError(f"invalid pattern: {error}") from None
                pool = [n for n in pool if any(regex.search(t) for t in (n.id, n.name, *n.aliases))]
            if type is not None:
                pool = [n for n in pool if n.type == type]
            pool.sort(key=lambda n: self._row_of[n.id])
            return pool[:limit]

    def _nodes_by_key(self, key: str) -> list[Node]:
        return [self._nodes[node_id] for node_id in self._by_key.get(key, ())]

    def lookup(self, keys: Iterable[str]) -> dict[str, list[Node]]:
        with self._lock:
            found = {}
            for key in keys:
                holders = self._by_key.get(key)
                if holders:
                    found[key] = sorted((self._nodes[i] for i in holders), key=lambda n: self._row_of[n.id])
            return found

    def nodes(
        self, *, type: str | None = None, unassigned: bool | None = None, scaffold: bool | None = None
    ) -> list[Node]:
        with self._lock:
            return [
                node
                for node in self._nodes.values()
                if (type is None or node.type == type)
                and (unassigned is None or node.unassigned == unassigned)
                and (scaffold is None or node.scaffold == scaffold)
            ]

    def create_node(self, node: Node) -> Node:
        if not is_valid_id(node.id):
            raise StoreError(f"invalid node id '{node.id}'")
        if not node.name.strip():
            raise StoreError("a node needs a name")
        with self.transaction():
            if node.id in self._nodes:
                raise StoreError(f"node '{node.id}' already exists")
            parent = node.parent or ROOT_ID
            now = node.created_at or time.time()
            cursor = self._db.execute(
                "INSERT INTO node(id, name, key, type, parent, description, scaffold, unassigned, created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    node.id,
                    node.name.strip(),
                    match_key(node.name),
                    node.type,
                    self._row(parent),
                    node.description,
                    int(node.scaffold),
                    int(node.unassigned),
                    now,
                ),
            )
            rowid = cursor.lastrowid
            self._row_of[node.id] = rowid
            self._id_of[rowid] = node.id
            aliases = self._write_aliases(rowid, node.aliases, node.name)
            stored = node.with_changes(name=node.name.strip(), parent=parent, aliases=aliases, created_at=now)
            self._remember(stored)
            return stored

    def _write_aliases(self, rowid: int, aliases: Iterable[str], name: str) -> tuple[str, ...]:
        self._db.execute("DELETE FROM alias WHERE node=?", (rowid,))
        kept: dict[str, str] = {}
        for alias in aliases:
            key = match_key(alias)
            if key and key != match_key(name):
                kept.setdefault(key, alias.strip())
        self._db.executemany(
            "INSERT INTO alias(key, node, alias) VALUES(?,?,?)", [(key, rowid, alias) for key, alias in kept.items()]
        )
        return tuple(sorted(kept.values()))

    def update_node(
        self,
        node_id: str,
        *,
        name: str | None = None,
        type: str | None = None,
        aliases: Sequence[str] | None = None,
        description: str | None = None,
        scaffold: bool | None = None,
    ) -> Node:
        with self.transaction():
            old = self._require(node_id)
            rowid = self._row(node_id)
            new_name = (name or old.name).strip()
            new_aliases = old.aliases if aliases is None else tuple(aliases)
            if name is not None or aliases is not None:
                new_aliases = self._write_aliases(rowid, new_aliases, new_name)
            new = old.with_changes(
                name=new_name,
                type=type or old.type,
                aliases=new_aliases,
                description=old.description if description is None else description,
                scaffold=old.scaffold if scaffold is None else scaffold,
            )
            self._db.execute(
                "UPDATE node SET name=?, key=?, type=?, description=?, scaffold=? WHERE rowid=?",
                (new.name, match_key(new.name), new.type, new.description, int(new.scaffold), rowid),
            )
            self._replace(old, new)
            if (new.name, new.aliases) != (old.name, old.aliases):
                self._reindex_node(rowid, new)
            return new

    def _reindex_node(self, rowid: int, node: Node) -> None:
        """The node name is part of each statement's search context; keep it current."""
        rows = self._db.execute(
            "SELECT id, aspect, view, value, text FROM statement WHERE node=? AND status=?", (rowid, STATUS_ACTIVE)
        ).fetchall()
        for statement_id, aspect, view, value, text in rows:
            self._db.execute("DELETE FROM statement_fts WHERE rowid=?", (statement_id,))
            self._index_text(statement_id, node, aspect, view, value, text)

    def move_node(self, node_id: str, parent_id: str) -> Node:
        with self.transaction():
            old = self._require(node_id)
            self._require(parent_id)
            if node_id == ROOT_ID:
                raise StoreError("the root cannot be moved")
            if parent_id == node_id or any(a.id == node_id for a in self.ancestors(parent_id)):
                raise StoreError(f"moving '{node_id}' below '{parent_id}' would create a cycle")
            if old.parent == parent_id:
                return old
            self._db.execute("UPDATE node SET parent=? WHERE rowid=?", (self._row(parent_id), self._row(node_id)))
            return self._replace(old, old.with_changes(parent=parent_id))

    def mark_unassigned(self, node_id: str, unassigned: bool = True) -> Node:
        with self.transaction():
            old = self._require(node_id)
            if old.unassigned == unassigned:
                return old
            self._db.execute("UPDATE node SET unassigned=? WHERE rowid=?", (int(unassigned), self._row(node_id)))
            return self._replace(old, old.with_changes(unassigned=unassigned))

    def remove_empty_node(self, node_id: str) -> bool:
        with self.transaction():
            node = self._nodes.get(node_id)
            if node is None or node_id == ROOT_ID or self._children.get(node_id):
                return False
            rowid = self._row(node_id)
            holds_data = self._db.execute(
                "SELECT EXISTS(SELECT 1 FROM statement WHERE node=?1) OR EXISTS(SELECT 1 FROM document WHERE node=?1) "
                "OR EXISTS(SELECT 1 FROM edge WHERE source=?1 OR target=?1)",
                (rowid,),
            ).fetchone()[0]
            if holds_data:
                return False
            self._drop_node(node)
            return True

    def _require(self, node_id: str) -> Node:
        node = self._nodes.get(node_id)
        if node is None:
            raise NotFound(f"unknown node '{node_id}'")
        return node

    # --- one thing, one node -----------------------------------------------------

    def _kept_by_hand(self, node_id: str) -> Node:
        """A node whose name and aliases a person may change here. Those of a scaffold node come
        from scaffold.yaml, and the next load of the files would silently take the change back."""
        node = self._require(node_id)
        if node.scaffold:
            raise StoreError(f"'{node.name}' is a scaffold node: its name and aliases are set in scaffold.yaml")
        return node

    def add_alias(self, node_id: str, alias: str, *, by: str = "") -> Node:
        with self.transaction():
            node = self._kept_by_hand(node_id)
            key = match_key(alias)
            if not key:
                raise StoreError("an alias needs at least one letter or digit")
            if key in {match_key(known) for known in (node.name, *node.aliases)}:
                return node
            added = self.update_node(node_id, aliases=[*node.aliases, alias])
            self.log("alias_added", {"node": node_id, "alias": alias.strip(), "by": by})
            return added

    def remove_alias(self, node_id: str, alias: str, *, by: str = "") -> Node:
        with self.transaction():
            node = self._kept_by_hand(node_id)
            key = match_key(alias)
            gone = [known for known in node.aliases if match_key(known) == key]
            if not gone:
                raise NotFound(f"node '{node_id}' has no alias '{alias}'")
            removed = self.update_node(node_id, aliases=[known for known in node.aliases if known not in gone])
            self.log("alias_removed", {"node": node_id, "alias": gone[0], "by": by})
            return removed

    def rename_node(self, node_id: str, name: str, *, by: str = "") -> Node:
        name = name.strip()
        if not name:
            raise StoreError("a node needs a name")
        with self.transaction():
            node = self._kept_by_hand(node_id)
            if name == node.name:
                return node
            renamed = self.update_node(node_id, name=name, aliases=[*node.aliases, node.name])
            self.log("node_renamed", {"node": node_id, "from": node.name, "to": name, "by": by})
            return renamed

    def merge_node(self, node_id: str, into: str, *, by: str = "", reference_aspects: Collection[str] = ()) -> Node:
        with self.transaction():
            going = self._require(node_id)
            self._require(into)
            if node_id == into:
                raise StoreError(f"'{going.name}' cannot be merged into itself")
            if going.scaffold:
                raise StoreError(f"'{going.name}' is a scaffold node and is never merged away; take it out of scaffold.yaml first")
            if any(ancestor.id == node_id for ancestor in self.ancestors(into)):
                self.move_node(into, going.parent or ROOT_ID)  # it takes the place of what it is about to replace
            children = list(self._children.get(node_id, ()))
            for child in children:
                self.move_node(child, into)
            moved = self._move_contents(self._row(node_id), self._row(into))
            moved["rekeyed"] = self._follow_in_reference_keys(node_id, into, reference_aspects)
            self._db.execute("UPDATE capture_queue SET focus=? WHERE focus=?", (into, node_id))
            merged = self._take_over_names(going, self._require(into))
            self._drop_node(going)
            self._reindex_node(self._row(into), merged)
            self.log("node_merged", {"node": node_id, "name": going.name, "into": into, "by": by, "children": len(children), **moved})
            return merged

    def _move_contents(self, going: int, staying: int) -> dict[str, int]:
        """Statements, documents and edges of one node row become those of another. Returns how many of each."""
        self._mutations += 1
        statements = self._db.execute("UPDATE statement SET node=? WHERE node=?", (staying, going)).rowcount
        self._vectors.regroup(going, staying)
        documents = self._db.execute("UPDATE document SET node=? WHERE node=?", (staying, going)).rowcount
        self._section_vectors.regroup(going, staying)
        # An edge between the two would point from the node to itself. An edge that then says
        # what another edge of the same statement says already is left behind and removed.
        self._db.execute(
            "DELETE FROM edge WHERE (source=?1 AND target=?2) OR (source=?2 AND target=?1)", (going, staying)
        )
        edges = sum(
            self._db.execute(f"UPDATE OR IGNORE edge SET {end}=? WHERE {end}=?", (staying, going)).rowcount
            for end in ("source", "target")
        )
        self._db.execute("DELETE FROM edge WHERE source=?1 OR target=?1", (going,))
        return {"statements": statements, "documents": documents, "edges": edges}

    def _follow_in_reference_keys(self, going: str, staying: str, aspects: Collection[str]) -> int:
        """Where the comparison key of a reference value names the node that goes, let it name the one
        that stays - or two statements that now mean the same node would still compare as different."""
        rekeyed = 0
        for chunk in _chunks(sorted({norm(aspect) for aspect in aspects})):
            rows = self._db.execute(
                f"SELECT id, value_key FROM statement WHERE aspect_key IN ({_marks(len(chunk))}) AND instr(value_key, ?) > 0",
                [*chunk, going],
            ).fetchall()
            for statement_id, key in rows:
                named = key.split(REFERENCE_KEY_SEPARATOR)
                if going in named:
                    followed = reference_key(staying if node_id == going else node_id for node_id in named)
                    self._db.execute("UPDATE statement SET value_key=? WHERE id=?", (followed, statement_id))
                    rekeyed += 1
        return rekeyed

    def _take_over_names(self, going: Node, staying: Node) -> Node:
        """What the node that goes was called, the one that stays is called too - unless its names are its file's."""
        if staying.scaffold:
            return staying
        aliases = self._write_aliases(self._row(staying.id), [*staying.aliases, going.name, *going.aliases, going.id], staying.name)
        return self._replace(staying, staying.with_changes(aliases=aliases))

    def _drop_node(self, node: Node) -> None:
        """Take a node out of the file and out of the tree. Whatever hung on it must be gone already."""
        rowid = self._row(node.id)
        self._db.execute("DELETE FROM alias WHERE node=?", (rowid,))
        self._db.execute("DELETE FROM node WHERE rowid=?", (rowid,))
        self._forget(node)
        self._children.pop(node.id, None)
        del self._row_of[node.id]
        del self._id_of[rowid]

    def ancestors(self, node_id: str) -> list[Node]:
        with self._lock:
            # A damaged file may hold a cycle among the parents: the chain ends where it would repeat.
            chain: list[Node] = []
            seen = {node_id}
            current = self._nodes.get(node_id)
            while current is not None and current.parent is not None and current.parent not in seen:
                current = self._nodes.get(current.parent)
                if current is not None:
                    seen.add(current.id)
                    chain.append(current)
            return chain

    def children(self, node_id: str) -> list[Node]:
        with self._lock:
            return [self._nodes[child] for child in self._children.get(node_id, ())]

    def descendants(self, node_id: str) -> list[Node]:
        with self._lock:
            found: list[Node] = []
            seen = {node_id}
            queue = deque(self._children.get(node_id, ()))
            while queue:
                current = queue.popleft()
                if current in seen:
                    continue  # only in a damaged file, see ``ancestors``
                seen.add(current)
                found.append(self._nodes[current])
                queue.extend(self._children.get(current, ()))
            return found

    def node_load(self, node_ids: Collection[str]) -> dict[str, int]:
        with self._lock:
            load = dict.fromkeys(node_ids, 0)
            rows = self._rows(node_ids)
            for chunk in _chunks(rows):
                for table in ("statement", "document"):
                    for rowid, count in self._db.execute(
                        f"SELECT node, COUNT(*) FROM {table} WHERE node IN ({_marks(len(chunk))}) GROUP BY node", chunk
                    ):
                        load[self._id_of[rowid]] += count
            return load

    # --- statements --------------------------------------------------------------

    def add_statement(
        self, draft: StatementDraft, vector: np.ndarray | None = None, *, by: str = "", reason: str = ""
    ) -> Statement:
        if draft.status not in STATUSES:
            raise StoreError(f"unknown status '{draft.status}'")
        with self.transaction():
            node = self._require(draft.node)
            node_row = self._row(draft.node)
            created_at = draft.created_at if draft.created_at is not None else time.time()
            cursor = self._db.execute(
                "INSERT INTO statement(node, aspect, aspect_key, view, view_key, value, value_key, text, kind, "
                "modality, activity, polarity, revision, cardinality, free_aspect, status, replaced_by, source, "
                "author, session, document, created_at, vector) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    node_row,
                    draft.aspect,
                    norm(draft.aspect),
                    draft.view,
                    norm(draft.view),
                    draft.value,
                    draft.value_key,
                    draft.text,
                    draft.kind,
                    draft.modality,
                    draft.activity,
                    draft.polarity,
                    int(draft.revision),
                    draft.cardinality,
                    int(draft.free_aspect),
                    draft.status,
                    draft.replaced_by,
                    draft.source,
                    draft.author,
                    draft.session,
                    draft.document,
                    created_at,
                    None if vector is None else to_blob(vector),
                ),
            )
            statement_id = cursor.lastrowid
            if draft.status == STATUS_ACTIVE:
                self._mutations += 1
                self._index_text(statement_id, node, draft.aspect, draft.view, draft.value, draft.text)
                if vector is not None:
                    self._vectors.add(statement_id, as_stored(vector), node_row)
            else:
                self._record_change(statement_id, created_at, "", draft.status, draft.replaced_by, by, reason)
            return self._statement(statement_id)

    def _index_text(self, statement_id: int, node: Node, aspect: str, view: str, value: str, text: str) -> None:
        self._db.execute(
            "INSERT INTO statement_fts(rowid, text, context) VALUES(?,?,?)",
            (
                statement_id,
                _searchable(text),
                _searchable(node.name, *node.aliases, aspect_label(aspect, view), value),
            ),
        )

    def _statement(self, statement_id: int) -> Statement:
        row = self._db.execute(
            f"SELECT {_STATEMENT_COLUMNS} FROM statement s WHERE s.id=?", (statement_id,)
        ).fetchone()
        if row is None:
            raise NotFound(f"unknown statement #{statement_id}")
        return self._to_statement(row)

    def _to_statement(self, row: tuple) -> Statement:
        values = list(row)
        values[_NODE] = self._id_of[values[_NODE]]
        values[_REVISION], values[_FREE_ASPECT] = bool(values[_REVISION]), bool(values[_FREE_ASPECT])
        return Statement(*values)

    def get_statement(self, statement_id: int) -> Statement | None:
        with self._lock:
            row = self._db.execute(
                f"SELECT {_STATEMENT_COLUMNS} FROM statement s WHERE s.id=?", (statement_id,)
            ).fetchone()
            return None if row is None else self._to_statement(row)

    def get_statements(self, statement_ids: Iterable[int]) -> list[Statement]:
        ids = list(dict.fromkeys(statement_ids))
        with self._lock:
            found: dict[int, Statement] = {}
            for chunk in _chunks(ids):
                for row in self._db.execute(
                    f"SELECT {_STATEMENT_COLUMNS} FROM statement s WHERE s.id IN ({_marks(len(chunk))})", chunk
                ):
                    found[row[0]] = self._to_statement(row)
            return [found[i] for i in ids if i in found]

    def set_status(
        self,
        statement_id: int,
        status: str,
        *,
        replaced_by: int | None = None,
        by: str = "",
        reason: str = "",
        caused_by: int | None = None,
        conflict: int | None = None,
    ) -> Statement:
        if status not in STATUSES:
            raise StoreError(f"unknown status '{status}'")
        with self.transaction():
            row = self._db.execute(
                "SELECT status, replaced_by, node, aspect, view, value, text, vector FROM statement WHERE id=?",
                (statement_id,),
            ).fetchone()
            if row is None:
                raise NotFound(f"unknown statement #{statement_id}")
            old_status, old_replaced_by, node_row, aspect, view, value, text, blob = row
            if status == STATUS_ACTIVE:
                replaced_by = None  # what stands is replaced by nothing
            if (status, replaced_by) == (old_status, old_replaced_by):
                return self._statement(statement_id)
            self._db.execute("UPDATE statement SET status=?, replaced_by=? WHERE id=?", (status, replaced_by, statement_id))
            self._record_change(statement_id, time.time(), old_status, status, replaced_by, by, reason, caused_by, conflict)
            was_active, is_active = old_status == STATUS_ACTIVE, status == STATUS_ACTIVE
            if was_active != is_active:
                self._mutations += 1
            if was_active and not is_active:
                self._db.execute("DELETE FROM statement_fts WHERE rowid=?", (statement_id,))
                self._vectors.remove(statement_id)
                self._db.execute("UPDATE edge SET active=0 WHERE statement=?", (statement_id,))
            elif is_active and not was_active:
                self._index_text(statement_id, self._nodes[self._id_of[node_row]], aspect, view, value, text)
                if blob is not None:
                    self._vectors.add(statement_id, from_blob(blob), node_row)
                self._db.execute("UPDATE edge SET active=1 WHERE statement=?", (statement_id,))
            return self._statement(statement_id)

    def statements_for(
        self,
        node_ids: Collection[str] | None,
        *,
        active_only: bool = True,
        aspect: str | None = None,
        view: str | None = None,
    ) -> list[Statement]:
        conditions, arguments = [], []
        if active_only:
            # Nearly every statement is active, so the status says almost nothing - but its index
            # looks as good to the planner as the one that starts with the node. The unary plus
            # keeps the status out of the choice; ``statement_slot`` still checks it without the row.
            conditions.append("s.status=?" if node_ids is None else "+s.status=?")
            arguments.append(STATUS_ACTIVE)
        if aspect is not None:
            conditions.append("s.aspect_key=?")
            arguments.append(norm(aspect))
        if view is not None:
            conditions.append("s.view_key=?")
            arguments.append(norm(view))
        with self._lock:
            if node_ids is None:
                where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
                rows = self._db.execute(f"SELECT {_STATEMENT_COLUMNS} FROM statement s {where}", arguments).fetchall()
            else:
                rows = []
                for chunk in _chunks(self._rows(node_ids)):
                    where = " AND ".join([f"s.node IN ({_marks(len(chunk))})", *conditions])
                    rows += self._db.execute(
                        f"SELECT {_STATEMENT_COLUMNS} FROM statement s WHERE {where}", [*chunk, *arguments]
                    ).fetchall()
            rows.sort(key=lambda row: row[0])
            return [self._to_statement(row) for row in rows]

    # --- history -----------------------------------------------------------------

    def _record_change(
        self,
        statement_id: int,
        at: float,
        old_status: str,
        status: str,
        replaced_by: int | None,
        by: str,
        reason: str,
        caused_by: int | None = None,
        conflict: int | None = None,
    ) -> None:
        self._db.execute(
            "INSERT INTO history(statement, at, old_status, status, replaced_by, changed_by, reason, caused_by, conflict) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (statement_id, at, old_status, status, replaced_by, by, reason, caused_by, conflict),
        )

    def history(
        self,
        *,
        statement: int | None = None,
        node: str | None = None,
        aspect: str | None = None,
        view: str | None = None,
        limit: int | None = None,
    ) -> list[StatusChange]:
        conditions: list[str] = []
        arguments: list[int | str] = []
        if statement is not None:
            conditions.append("h.statement=?")
            arguments.append(statement)
        if aspect is not None:
            conditions.append("s.aspect_key=?")
            arguments.append(norm(aspect))
        if view is not None:
            conditions.append("s.view_key=?")
            arguments.append(norm(view))
        with self._lock:
            if node is not None:
                if node not in self._row_of:
                    return []
                conditions.append("s.node=?")
                arguments.append(self._row_of[node])
            where_it_stands = "" if (node, aspect, view) == (None, None, None) else "JOIN statement s ON s.id=h.statement"
            where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
            rows = self._db.execute(
                "SELECT h.id, h.statement, h.at, h.old_status, h.status, h.replaced_by, h.changed_by, h.reason, "
                f"h.caused_by, h.conflict FROM history h {where_it_stands} {where} ORDER BY h.id DESC LIMIT ?",
                [*arguments, _NO_LIMIT if limit is None else limit],
            ).fetchall()
            return [StatusChange(*row) for row in reversed(rows)]

    # --- search ------------------------------------------------------------------

    def _match_expression(self, query: str, expand: Sequence[str], vocabulary: str) -> str:
        terms = fts_terms(query, expand)
        if len(terms) > 1:
            words = [t.strip('"') for t in terms if " " not in t]
            common = set()
            for chunk in _chunks(words):
                for term, docs in self._db.execute(
                    f"SELECT term, doc FROM {vocabulary} WHERE term IN ({_marks(len(chunk))})", chunk
                ):
                    if docs > COMMON_TERM_DOCS:
                        common.add(term)
            rare = [t for t in terms if t.strip('"') not in common]
            if rare:
                terms = rare
        return " OR ".join(terms)

    def _fill_scope(self, scope: Collection[str]) -> None:
        self._db.execute("DELETE FROM temp.scope")
        self._db.executemany("INSERT OR IGNORE INTO temp.scope(node) VALUES(?)", [(r,) for r in self._rows(scope)])

    def search_text(
        self, query: str, *, scope: Collection[str] | None = None, limit: int = 40, expand: Sequence[str] = ()
    ) -> list[Hit]:
        with self._lock:
            expression = self._match_expression(query, expand, "statement_vocab")
            if not expression or (scope is not None and not scope):
                return []
            if scope is None:
                sql = (
                    f"SELECT rowid, {_STATEMENT_RANK} AS rank FROM statement_fts "
                    "WHERE statement_fts MATCH ? ORDER BY rank, rowid LIMIT ?"
                )
            else:
                self._fill_scope(scope)
                sql = (
                    f"SELECT statement_fts.rowid, {_STATEMENT_RANK} AS rank FROM statement_fts "
                    "JOIN statement s ON s.id=statement_fts.rowid JOIN temp.scope c ON c.node=s.node "
                    "WHERE statement_fts MATCH ? ORDER BY rank, statement_fts.rowid LIMIT ?"
                )
            return [Hit(rowid, -rank) for rowid, rank in self._db.execute(sql, (expression, limit))]

    def search_vector(
        self, vector: np.ndarray, *, scope: Collection[str] | None = None, limit: int = 40
    ) -> list[Hit]:
        with self._lock:
            groups = None if scope is None else self._rows(scope)
            return [Hit(key, score) for key, score in self._vectors.search(vector, limit, groups)]

    def similarities(self, vector: np.ndarray, statement_ids: Collection[int]) -> dict[int, float]:
        with self._lock:
            return self._vectors.scores(vector, statement_ids)

    def term_statistics(self, terms: Collection[str]) -> tuple[int, dict[str, int]]:
        with self._lock:
            total = self._db.execute("SELECT COUNT(*) FROM statement WHERE status=?", (STATUS_ACTIVE,)).fetchone()[0]
            found: dict[str, int] = {}
            for chunk in _chunks(list(dict.fromkeys(terms))):
                found.update(
                    self._db.execute(
                        f"SELECT term, doc FROM statement_vocab WHERE term IN ({_marks(len(chunk))})", chunk
                    )
                )
            return total, found

    def contains_phrase(self, phrase: str) -> bool:
        words = tokens(phrase)
        if not words:
            return False
        expression = '"' + " ".join(words) + '"'
        with self._lock:
            return any(
                self._db.execute(f"SELECT 1 FROM {table} WHERE {table} MATCH ? LIMIT 1", (expression,)).fetchone()
                for table in ("statement_fts", "section_fts")
            )

    def aspect_usage(self, *, except_aspects: Collection[str] = (), limit: int | None = None) -> list[AspectUse]:
        excluded = {norm(name) for name in except_aspects}
        with self._lock:
            rows = self._db.execute(
                "SELECT aspect_key, view_key, aspect, view, value, free_aspect FROM statement WHERE status=? ORDER BY id DESC",
                (STATUS_ACTIVE,),
            ).fetchall()
        found: dict[tuple[str, str], list[tuple[str, str, str, int]]] = {}
        for aspect_key, view_key, *written in rows:
            if aspect_key not in excluded:
                found.setdefault((aspect_key, view_key), []).append(tuple(written))
        ranked = sorted(found, key=lambda key: (-len(found[key]), key))[:limit]
        return [self._use(found[key]) for key in ranked]

    @staticmethod
    def _use(written: list[tuple[str, str, str, int]]) -> AspectUse:
        """One entry of ``aspect_usage`` from the statements on an aspect and view, newest first."""
        # The names may have been written in several spellings: show one, always the same.
        aspect, view = min((aspect, view) for aspect, view, _, _ in written)
        values = tuple(dict.fromkeys(value for _, _, value, _ in written))
        return AspectUse(aspect, view, len(written), sum(free for *_, free in written), values[:_EXAMPLE_VALUES])

    def counts(self) -> dict[str, int]:
        with self._lock:

            def one(sql: str) -> int:
                return self._db.execute(sql).fetchone()[0]

            totals = {
                "nodes": len(self._nodes) - 1,
                "unassigned": sum(1 for n in self._nodes.values() if n.unassigned),
                "edges": one("SELECT COUNT(*) FROM edge WHERE active=1"),
                "documents": one("SELECT COUNT(*) FROM document"),
                "conflicts_open": one("SELECT COUNT(*) FROM conflict WHERE status='open'"),
                "check_queue": one("SELECT COUNT(*) FROM check_queue WHERE parked=0"),
                "checks_parked": one("SELECT COUNT(*) FROM check_queue WHERE parked=1"),
                "capture_queue": one("SELECT COUNT(*) FROM capture_queue WHERE parked=0"),
                "captures_parked": one("SELECT COUNT(*) FROM capture_queue WHERE parked=1"),
            }
            by_status = dict(self._db.execute("SELECT status, COUNT(*) FROM statement GROUP BY status"))
            for status in STATUSES:
                totals[f"statements_{status}"] = by_status.get(status, 0)
            return totals

    # --- edges -------------------------------------------------------------------

    def add_edge(self, edge: Edge) -> Edge:
        with self.transaction():
            source, target = self._row(edge.source), self._row(edge.target)
            self._db.execute(
                "INSERT OR IGNORE INTO edge(source, type, target, statement, active) VALUES(?,?,?,?,?)",
                (source, edge.type, target, edge.statement, int(edge.active)),
            )
            edge_id = self._db.execute(
                "SELECT id FROM edge WHERE source=? AND type=? AND target=? AND statement=?",
                (source, edge.type, target, edge.statement),
            ).fetchone()[0]
            return Edge(edge.source, edge.type, edge.target, edge.statement, id=edge_id, active=edge.active)

    def edges_of(self, node_ids: Collection[str], *, direction: Direction = "both") -> list[Edge]:
        with self._lock:
            found: dict[int, Edge] = {}
            columns = [c for c, wanted in (("source", "out"), ("target", "in")) if direction in (wanted, "both")]
            for chunk in _chunks(self._rows(node_ids)):
                for column in columns:
                    for edge_id, source, type_, target, statement in self._db.execute(
                        f"SELECT id, source, type, target, statement FROM edge "
                        f"WHERE active=1 AND {column} IN ({_marks(len(chunk))})",
                        chunk,
                    ):
                        found[edge_id] = Edge(self._id_of[source], type_, self._id_of[target], statement, id=edge_id)
            return [found[edge_id] for edge_id in sorted(found)]

    def neighbors(self, node_id: str, *, depth: int = 1, max_fanout: int = 25, max_nodes: int = 60) -> Neighborhood:
        with self._lock:
            start = self._require(node_id)
            hops: dict[str, int] = {start.id: 0}
            edges: dict[tuple, Edge] = {}
            truncated: dict[str, int] = {}
            frontier = [start.id]
            for hop in range(1, max(1, depth) + 1):
                following: list[str] = []
                for current in frontier:
                    links = self._links(current)
                    if current != start.id and len(links) > max_fanout:
                        truncated["fan_out_cap"] = truncated.get("fan_out_cap", 0) + 1
                        continue
                    for edge in links:
                        other = edge.target if edge.source == current else edge.source
                        if other not in hops:
                            if len(hops) >= max_nodes:
                                truncated["node_cap"] = truncated.get("node_cap", 0) + 1
                                continue
                            hops[other] = hop
                            following.append(other)
                        edges[(edge.source, edge.type, edge.target, edge.statement)] = edge
                frontier = following
                if not frontier:
                    break
            ordered = sorted(hops.items(), key=lambda item: (item[1], self._row_of[item[0]]))
            return Neighborhood(
                start=start.id,
                nodes=tuple((self._nodes[i], hop) for i, hop in ordered),
                edges=tuple(edges[key] for key in sorted(edges)),
                truncated=truncated,
            )

    def _links(self, node_id: str) -> list[Edge]:
        """Typed edges plus the hierarchy around one node. The root links nothing."""
        links = self.edges_of([node_id])
        node = self._nodes[node_id]
        if node.parent is not None and node.parent != ROOT_ID:
            links.append(Edge(node_id, HIERARCHY_EDGE, node.parent, 0))
        if node_id != ROOT_ID:
            links.extend(Edge(child, HIERARCHY_EDGE, node_id, 0) for child in self._children.get(node_id, ()))
        return links

    # --- documents ---------------------------------------------------------------

    def put_document(
        self,
        document: Document,
        sections: Sequence[tuple[str, str]],
        vectors: np.ndarray | None = None,
    ) -> Document:
        if vectors is not None and len(vectors) != len(sections):
            raise StoreError("one vector per section is required")
        digest = hashlib.sha256(document.text.encode("utf-8")).hexdigest()
        now = document.updated_at or time.time()
        with self.transaction():
            self._mutations += 1
            node_row = self._row(document.node) if document.node else None
            row = self._db.execute(
                "SELECT rowid, title, text, digest, version, author, updated_at FROM document WHERE key=?",
                (document.key,),
            ).fetchone()
            if row is None:
                cursor = self._db.execute(
                    "INSERT INTO document(key, title, node, text, digest, version, author, created_at, updated_at) "
                    "VALUES(?,?,?,?,?,1,?,?,?)",
                    (document.key, document.title, node_row, document.text, digest, document.author, now, now),
                )
                self._write_sections(cursor.lastrowid, document.title, node_row, sections, vectors)
            else:
                rowid, old_title, old_text, old_digest, old_version, old_author, old_updated = row
                if old_digest == digest:
                    self._db.execute("UPDATE document SET title=?, node=? WHERE rowid=?", (document.title, node_row, rowid))
                    if old_title != document.title:
                        self._write_sections(rowid, document.title, node_row, sections, vectors)
                    else:
                        self._regroup_sections(rowid, node_row)
                else:
                    self._db.execute(
                        "INSERT INTO document_version(document, version, title, text, digest, author, created_at) "
                        "VALUES(?,?,?,?,?,?,?)",
                        (rowid, old_version, old_title, old_text, old_digest, old_author, old_updated),
                    )
                    self._db.execute(
                        "UPDATE document SET title=?, node=?, text=?, digest=?, version=?, author=?, updated_at=? "
                        "WHERE rowid=?",
                        (document.title, node_row, document.text, digest, old_version + 1, document.author, now, rowid),
                    )
                    self._write_sections(rowid, document.title, node_row, sections, vectors)
            stored = self.get_document(document.key)
            assert stored is not None
            return stored

    def _write_sections(
        self,
        document_row: int,
        title: str,
        node_row: int | None,
        sections: Sequence[tuple[str, str]],
        vectors: np.ndarray | None,
    ) -> None:
        for (old_id,) in self._db.execute("SELECT id FROM section WHERE document=?", (document_row,)).fetchall():
            self._db.execute("DELETE FROM section_fts WHERE rowid=?", (old_id,))
            self._section_vectors.remove(old_id)
        self._db.execute("DELETE FROM section WHERE document=?", (document_row,))
        for index, (heading, text) in enumerate(sections):
            vector = None if vectors is None else vectors[index]
            cursor = self._db.execute(
                "INSERT INTO section(document, idx, heading, text, vector) VALUES(?,?,?,?,?)",
                (document_row, index, heading, text, None if vector is None else to_blob(vector)),
            )
            self._db.execute(
                "INSERT INTO section_fts(rowid, text, context) VALUES(?,?,?)",
                (cursor.lastrowid, _searchable(text), _searchable(title, heading)),
            )
            if vector is not None:
                self._section_vectors.add(cursor.lastrowid, as_stored(vector), node_row or 0)

    def _regroup_sections(self, document_row: int, node_row: int | None) -> None:
        for section_id, blob in self._db.execute("SELECT id, vector FROM section WHERE document=?", (document_row,)):
            if blob is not None:
                self._section_vectors.add(section_id, from_blob(blob), node_row or 0)

    def get_document(self, key: str, *, version: int | None = None) -> Document | None:
        with self._lock:
            row = self._db.execute(
                "SELECT rowid, key, title, node, text, digest, version, author, created_at, updated_at "
                "FROM document WHERE key=?",
                (key,),
            ).fetchone()
            if row is None:
                return None
            rowid, key, title, node_row, text, digest, current, author, created_at, updated_at = row
            node = self._id_of.get(node_row) if node_row is not None else None
            if version is None or version == current:
                return Document(key, title, text, node, current, digest, author, created_at, updated_at)
            old = self._db.execute(
                "SELECT title, text, digest, author, created_at FROM document_version WHERE document=? AND version=?",
                (rowid, version),
            ).fetchone()
            if old is None:
                return None
            return Document(key, old[0], old[1], node, version, old[2], old[3], created_at, old[4])

    def list_documents(self) -> list[Document]:
        with self._lock:
            rows = self._db.execute(
                "SELECT key, title, node, digest, version, author, created_at, updated_at FROM document "
                "ORDER BY updated_at DESC, key"
            ).fetchall()
            return [
                Document(key, title, "", self._id_of.get(node_row) if node_row is not None else None, version, digest, author, created_at, updated_at)
                for key, title, node_row, digest, version, author, created_at, updated_at in rows
            ]

    _SECTION_SQL = (
        "SELECT c.id, d.key, c.idx, c.heading, c.text, d.title, d.node FROM section c "
        "JOIN document d ON d.rowid=c.document"
    )

    def _to_section(self, row: tuple) -> Section:
        return Section(row[0], row[1], row[2], row[3], row[4], row[5], self._id_of.get(row[6]) if row[6] is not None else None)

    def sections_of(self, key: str) -> list[Section]:
        with self._lock:
            rows = self._db.execute(f"{self._SECTION_SQL} WHERE d.key=? ORDER BY c.idx", (key,))
            return [self._to_section(row) for row in rows]

    def get_sections(self, section_ids: Iterable[int]) -> list[Section]:
        ids = list(dict.fromkeys(section_ids))
        with self._lock:
            found: dict[int, Section] = {}
            for chunk in _chunks(ids):
                for row in self._db.execute(f"{self._SECTION_SQL} WHERE c.id IN ({_marks(len(chunk))})", chunk):
                    found[row[0]] = self._to_section(row)
            return [found[i] for i in ids if i in found]

    def search_documents(
        self,
        *,
        query: str | None = None,
        vector: np.ndarray | None = None,
        scope: Collection[str] | None = None,
        limit: int = 40,
        expand: Sequence[str] = (),
    ) -> list[Hit]:
        if (query is None) == (vector is None):
            raise StoreError("search_documents needs either a query or a vector")
        with self._lock:
            if vector is not None:
                groups = None if scope is None else [0, *self._rows(scope)]
                return [Hit(key, score) for key, score in self._section_vectors.search(vector, limit, groups)]
            expression = " OR ".join(fts_terms(query or "", expand))
            if not expression:
                return []
            if scope is None:
                sql = (
                    f"SELECT rowid, {_SECTION_RANK} AS rank FROM section_fts "
                    "WHERE section_fts MATCH ? ORDER BY rank, rowid LIMIT ?"
                )
            else:
                self._fill_scope(scope)
                sql = (
                    f"SELECT section_fts.rowid, {_SECTION_RANK} AS rank FROM section_fts "
                    "JOIN section c ON c.id=section_fts.rowid JOIN document d ON d.rowid=c.document "
                    "WHERE section_fts MATCH ? AND (d.node IS NULL OR d.node IN (SELECT node FROM temp.scope)) "
                    "ORDER BY rank, section_fts.rowid LIMIT ?"
                )
            return [Hit(rowid, -rank) for rowid, rank in self._db.execute(sql, (expression, limit))]

    # --- conflicts ---------------------------------------------------------------

    def open_conflict(self, kind: str, statement_ids: Sequence[int], note: str = "") -> Conflict:
        members = tuple(sorted(set(statement_ids)))
        if len(members) < 2:
            raise StoreError("a conflict needs at least two statements")
        with self.transaction():
            for existing in self.list_conflicts(statements=members[:1]):
                if existing.statements == members:
                    return existing
            cursor = self._db.execute(
                "INSERT INTO conflict(kind, note, created_at) VALUES(?,?,?)", (kind, note, time.time())
            )
            self._db.executemany(
                "INSERT INTO conflict_statement(conflict, statement) VALUES(?,?)",
                [(cursor.lastrowid, statement) for statement in members],
            )
            return self._conflict(cursor.lastrowid)

    _CONFLICT_COLUMNS = "id, kind, status, note, winner, created_at, resolved_at, assessment, outcome, decided_by"

    def get_conflict(self, conflict_id: int) -> Conflict | None:
        with self._lock:
            row = self._db.execute(f"SELECT {self._CONFLICT_COLUMNS} FROM conflict WHERE id=?", (conflict_id,)).fetchone()
            return None if row is None else self._to_conflict(row)

    def _to_conflict(self, row: tuple) -> Conflict:
        members = tuple(
            statement
            for (statement,) in self._db.execute(
                "SELECT statement FROM conflict_statement WHERE conflict=? ORDER BY statement", (row[0],)
            )
        )
        return Conflict(row[0], row[1], members, *row[2:])

    def _conflict(self, conflict_id: int) -> Conflict:
        conflict = self.get_conflict(conflict_id)
        if conflict is None:
            raise NotFound(f"unknown conflict C{conflict_id}")
        return conflict

    def join_conflict(self, conflict_id: int, statement_ids: Collection[int]) -> Conflict:
        with self.transaction():
            conflict = self.get_conflict(conflict_id)
            if conflict is None or not conflict.open:
                raise StoreError(f"conflict C{conflict_id} is not open")
            new = sorted(set(statement_ids) - set(conflict.statements))
            if not new:
                return conflict
            self._db.executemany(
                "INSERT INTO conflict_statement(conflict, statement) VALUES(?,?)", [(conflict_id, statement) for statement in new]
            )
            self._db.execute("UPDATE conflict SET assessment='' WHERE id=?", (conflict_id,))
            return self._conflict(conflict_id)

    def assess_conflict(self, conflict_id: int, assessment: str) -> Conflict:
        if assessment and assessment not in ASSESSMENTS:
            raise StoreError(f"unknown assessment '{assessment}' (one of: {', '.join(ASSESSMENTS)})")
        with self.transaction():
            self._conflict(conflict_id)  # an unknown one is the caller's mistake; a closed one just stays as it is
            self._db.execute("UPDATE conflict SET assessment=? WHERE id=? AND status='open'", (assessment, conflict_id))
            return self._conflict(conflict_id)

    def list_conflicts(
        self,
        *,
        open_only: bool = True,
        statements: Collection[int] | None = None,
        assessment: str | None = None,
        by_assessment: bool = False,
    ) -> list[Conflict]:
        with self._lock:
            involved: set[int] | None = None
            if statements is not None:
                involved = set()
                for chunk in _chunks(list(statements)):
                    involved.update(
                        conflict
                        for (conflict,) in self._db.execute(
                            f"SELECT DISTINCT conflict FROM conflict_statement WHERE statement IN ({_marks(len(chunk))})",
                            chunk,
                        )
                    )
                if not involved:
                    return []
            conditions, arguments = (["status='open'"] if open_only else []), []
            if assessment is not None:
                conditions.append("assessment=?")
                arguments.append(assessment)
            where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
            rows = self._db.execute(f"SELECT {self._CONFLICT_COLUMNS} FROM conflict {where} ORDER BY id", arguments).fetchall()
            found = [self._to_conflict(row) for row in rows if involved is None or row[0] in involved]
            if by_assessment:
                found.sort(key=lambda conflict: ASSESSMENT_ORDER.index(conflict.assessment))  # stable: by id within one
            return found

    def conflicts_of(self, statement_ids: Collection[int]) -> dict[int, int]:
        with self._lock:
            found: dict[int, int] = {}
            for chunk in _chunks(list(statement_ids)):
                for statement, conflict in self._db.execute(
                    "SELECT cs.statement, cs.conflict FROM conflict_statement cs JOIN conflict c ON c.id=cs.conflict "
                    f"WHERE c.status='open' AND cs.statement IN ({_marks(len(chunk))}) ORDER BY cs.conflict DESC",
                    chunk,
                ):
                    found[statement] = conflict
            return found

    def resolve_conflict(
        self, conflict_id: int, winner: int | None = None, note: str = "", *, outcome: str | None = None, by: str = ""
    ) -> Conflict:
        if outcome is None:
            outcome = OUTCOME_WINNER if winner is not None else ""
        elif outcome not in OUTCOMES:
            raise StoreError(f"unknown outcome '{outcome}' (one of: {', '.join(OUTCOMES)})")
        if outcome == OUTCOME_ALL_HOLD and winner is not None:
            raise StoreError(f"'{OUTCOME_ALL_HOLD}' names no winner: every statement of the conflict holds")
        if outcome in (OUTCOME_WINNER, OUTCOME_MERGED) and winner is None:
            raise StoreError(f"'{outcome}' needs the statement that holds")
        with self.transaction():
            conflict = self._conflict(conflict_id)
            if not conflict.open:
                raise StoreError(f"conflict C{conflict_id} is not open")
            if winner is not None and winner not in conflict.statements:
                raise StoreError(f"statement #{winner} is not part of conflict C{conflict_id}")
            self._db.execute(
                "UPDATE conflict SET status='resolved', winner=?, resolved_at=?, outcome=?, decided_by=?, "
                "note=CASE WHEN ?='' THEN note ELSE ? END WHERE id=?",
                (winner, time.time(), outcome, by, note, note, conflict_id),
            )
            if outcome == OUTCOME_ALL_HOLD:
                for a, b in combinations(conflict.statements, 2):
                    self.record_pair(a, b, VERDICT_COMPATIBLE, by=by)
            return self._conflict(conflict_id)

    # --- the capture queue ---------------------------------------------------------

    _CAPTURE_COLUMNS = "text, author, session, focus, said_at, routing, id, attempts, last_error, parked"

    @staticmethod
    def _to_capture(row: tuple) -> Capture:
        text, author, session, focus, said_at, routing, capture_id, attempts, last_error, parked = row
        return Capture(text, author, session, focus or None, said_at, json.loads(routing), capture_id, attempts, last_error, bool(parked))

    def _capture(self, capture_id: int) -> Capture:
        row = self._db.execute(f"SELECT {self._CAPTURE_COLUMNS} FROM capture_queue WHERE id=?", (capture_id,)).fetchone()
        if row is None:
            raise NotFound(f"unknown capture {capture_id}")
        return self._to_capture(row)

    def _captures(self, parked: bool, limit: int) -> list[Capture]:
        with self._lock:
            rows = self._db.execute(
                f"SELECT {self._CAPTURE_COLUMNS} FROM capture_queue WHERE parked=? ORDER BY id LIMIT ?", (int(parked), limit)
            ).fetchall()
            return [self._to_capture(row) for row in rows]

    def enqueue_capture(self, capture: Capture) -> Capture:
        said_at = capture.said_at if capture.said_at is not None else time.time()
        with self.transaction():
            cursor = self._db.execute(
                "INSERT INTO capture_queue(text, author, session, focus, said_at, routing) VALUES(?,?,?,?,?,?)",
                (capture.text, capture.author, capture.session, capture.focus or "", said_at, json.dumps(capture.routing)),
            )
            return self._capture(cursor.lastrowid)

    def pending_captures(self, limit: int = 50) -> list[Capture]:
        return self._captures(False, limit)

    def finish_capture(self, capture_id: int) -> None:
        with self.transaction():
            self._db.execute("DELETE FROM capture_queue WHERE id=?", (capture_id,))

    def fail_capture(self, capture_id: int, error: str, *, park_after: int | None = None) -> Capture:
        with self.transaction():
            attempts = self._capture(capture_id).attempts + 1
            parked = park_after is not None and attempts >= park_after
            self._db.execute(
                "UPDATE capture_queue SET attempts=?, last_error=?, parked=? WHERE id=?",
                (attempts, error, int(parked), capture_id),
            )
            if parked:
                self.log("capture_parked", {"capture": capture_id, "attempts": attempts, "error": error})
            return self._capture(capture_id)

    def parked_captures(self) -> list[Capture]:
        return self._captures(True, _NO_LIMIT)

    def retry_capture(self, capture_id: int) -> Capture:
        with self.transaction():
            self._capture(capture_id)
            self._db.execute("UPDATE capture_queue SET attempts=0, parked=0 WHERE id=?", (capture_id,))
            return self._capture(capture_id)

    def drop_capture(self, capture_id: int, *, by: str = "") -> Capture:
        with self.transaction():
            dropped = self._capture(capture_id)
            self._db.execute("DELETE FROM capture_queue WHERE id=?", (capture_id,))
            # Whoever drops a capture wants its words gone - a pasted secret, for one. The journal
            # says that something was dropped, by whom and why it had not been worked off; not what.
            self.log(
                "capture_dropped",
                {
                    "capture": capture_id,
                    "by": by,
                    "author": dropped.author,
                    "said_at": dropped.said_at,
                    "characters": len(dropped.text),
                    "error": dropped.last_error,
                },
            )
            return dropped

    # --- checker bookkeeping -----------------------------------------------------

    def enqueue_check(self, statement_id: int) -> None:
        with self.transaction():
            self._db.execute(
                "INSERT INTO check_queue(statement, queued_at) VALUES(?,?) ON CONFLICT(statement) DO UPDATE "
                "SET queued_at=excluded.queued_at, attempts=0, parked=0 WHERE parked=1",
                (statement_id, time.time()),
            )

    def pending_checks(self, limit: int = 50) -> list[int]:
        with self._lock:
            rows = self._db.execute("SELECT statement FROM check_queue WHERE parked=0 ORDER BY statement LIMIT ?", (limit,))
            return [statement for (statement,) in rows]

    def finish_check(self, statement_id: int) -> None:
        with self.transaction():
            self._db.execute("DELETE FROM check_queue WHERE statement=?", (statement_id,))

    def fail_check(self, statement_id: int, error: str, *, park_after: int | None = None) -> int:
        with self.transaction():
            row = self._db.execute("SELECT attempts FROM check_queue WHERE statement=?", (statement_id,)).fetchone()
            if row is None:
                return 0
            attempts = row[0] + 1
            parked = park_after is not None and attempts >= park_after
            self._db.execute(
                "UPDATE check_queue SET attempts=?, last_error=?, parked=? WHERE statement=?",
                (attempts, error, int(parked), statement_id),
            )
            if parked:
                self.log("check_parked", {"statement": statement_id, "attempts": attempts, "error": error})
            return attempts

    def parked_checks(self) -> dict[int, str]:
        with self._lock:
            return dict(self._db.execute("SELECT statement, last_error FROM check_queue WHERE parked=1 ORDER BY statement"))

    def record_pair(self, a: int, b: int, verdict: str, *, by: str = "") -> None:
        low, high = sorted((a, b))
        with self.transaction():
            self._db.execute(
                "INSERT OR REPLACE INTO checked_pair(a, b, verdict, judged_by, at) VALUES(?,?,?,?,?)",
                (low, high, verdict, by, time.time()),
            )

    def checked_pairs(self, statement_id: int) -> set[int]:
        return set(self.pair_verdicts(statement_id))

    def pair_verdicts(self, statement_id: int) -> dict[int, str]:
        with self._lock:
            rows = self._db.execute(
                "SELECT b, verdict FROM checked_pair WHERE a=?1 UNION ALL SELECT a, verdict FROM checked_pair WHERE b=?1",
                (statement_id,),
            )
            return dict(rows)

    def recorded_pairs(self, *, verdict: str | None = None) -> list[CheckedPair]:
        with self._lock:
            where, arguments = ("WHERE verdict=?", [verdict]) if verdict is not None else ("", [])
            rows = self._db.execute(f"SELECT a, b, verdict, judged_by, at FROM checked_pair {where} ORDER BY a, b", arguments)
            return [CheckedPair(*row) for row in rows]

    # --- journal and metadata ----------------------------------------------------

    def log(self, kind: str, data: dict) -> None:
        with self.transaction():
            cursor = self._db.execute(
                "INSERT INTO journal(at, kind, data) VALUES(?,?,?)",
                (time.time(), kind, json.dumps(data, ensure_ascii=False, default=str)),
            )
            if cursor.lastrowid % _JOURNAL_TRIM_EVERY == 0:
                self._trim_journal()

    def _trim_journal(self) -> None:
        """Cut every kind back to its newest entries.

        Kind by kind, not the journal as a whole: a thousand ``written`` entries must not
        push out the one that says why a proposal was refused or who merged two nodes.
        """
        self._db.execute(
            "DELETE FROM journal WHERE id IN (SELECT id FROM (SELECT id, ROW_NUMBER() OVER "
            "(PARTITION BY kind ORDER BY id DESC) AS place FROM journal) WHERE place > ?)",
            (_JOURNAL_KEEP,),
        )

    def journal(self, *, kind: str | None = None, limit: int = 50) -> list[dict]:
        with self._lock:
            where, arguments = ("WHERE kind=?", [kind]) if kind else ("", [])
            rows = self._db.execute(
                f"SELECT id, at, kind, data FROM journal {where} ORDER BY id DESC LIMIT ?", [*arguments, limit]
            ).fetchall()
            # What makes the entry - its number, time and kind - is not for its data to overwrite.
            return [{**json.loads(data), "id": number, "at": at, "kind": of_kind} for number, at, of_kind, data in rows]

    def get_meta(self, key: str) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
            return None if row is None else row[0]

    def set_meta(self, key: str, value: str) -> None:
        with self.transaction():
            self._db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?,?)", (key, value))

    # --- vectors -----------------------------------------------------------------

    def missing_vectors(self, limit: int) -> tuple[list[Statement], list[Section]]:
        with self._lock:
            statements = self._db.execute(
                f"SELECT {_STATEMENT_COLUMNS} FROM statement s WHERE s.vector IS NULL ORDER BY s.id LIMIT ?", (limit,)
            ).fetchall()
            sections = self._db.execute(
                f"{self._SECTION_SQL} WHERE c.vector IS NULL ORDER BY c.id LIMIT ?", (limit,)
            ).fetchall()
            return [self._to_statement(row) for row in statements], [self._to_section(row) for row in sections]

    def replace_vectors(self, statements: dict[int, np.ndarray], sections: dict[int, np.ndarray]) -> None:
        with self.transaction():
            self._mutations += 1
            for statement_id, vector in statements.items():
                row = self._db.execute("SELECT node, status FROM statement WHERE id=?", (statement_id,)).fetchone()
                if row is None:
                    continue
                self._db.execute("UPDATE statement SET vector=? WHERE id=?", (to_blob(vector), statement_id))
                if row[1] == STATUS_ACTIVE:
                    self._vectors.add(statement_id, as_stored(vector), row[0])
            for section_id, vector in sections.items():
                row = self._db.execute(
                    "SELECT COALESCE(d.node, 0) FROM section c JOIN document d ON d.rowid=c.document WHERE c.id=?",
                    (section_id,),
                ).fetchone()
                if row is None:
                    continue
                self._db.execute("UPDATE section SET vector=? WHERE id=?", (to_blob(vector), section_id))
                self._section_vectors.add(section_id, as_stored(vector), row[0])

    def clear_vectors(self) -> int:
        with self.transaction():
            newest = self._db.execute("SELECT COALESCE(MAX(id), 0) FROM statement WHERE vector IS NOT NULL").fetchone()[0]
            self._db.execute("UPDATE statement SET vector=NULL WHERE vector IS NOT NULL")
            self._db.execute("UPDATE section SET vector=NULL WHERE vector IS NOT NULL")
            self._mutations += 1
            self._vectors, self._section_vectors = VectorIndex(), VectorIndex()
            return newest
