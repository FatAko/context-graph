"""What is particular to the SQLite store: the version of a file and every step from version 1, the lock on
the file, what a damaged file must not do, the plans of its hot queries, and its tuning."""

from __future__ import annotations

import logging
import sqlite3
import subprocess
import sys

import numpy as np
import pytest

from contextgraph.constants import ROOT_ID
from contextgraph.model import Capture, Node, StatementDraft
from contextgraph.store import SQLiteStore, StoreError
from contextgraph.store import sqlite as sqlite_module
from helpers import version_1_file


@pytest.fixture
def store():
    opened = SQLiteStore(":memory:")
    opened.create_node(Node("backend", "Backend", "component", ROOT_ID))
    yield opened
    opened.close()


def note(store: SQLiteStore, text: str, **more):
    return store.add_statement(StatementDraft(node="backend", aspect="Note", value=text, text=text, **more))


def version_of(path) -> int:
    db = sqlite3.connect(path)
    try:
        return db.execute("PRAGMA user_version").fetchone()[0]
    finally:
        db.close()


def columns_of(path, table: str) -> list[str]:
    db = sqlite3.connect(path)
    try:
        return [row[1] for row in db.execute(f"PRAGMA table_info({table})")]
    finally:
        db.close()


@pytest.fixture
def old_file(tmp_path):
    """A version-1 file with one node in it."""
    path = tmp_path / "data" / "graph.db"
    db = version_1_file(path)
    db.execute(
        "INSERT INTO node(id, name, key, type, parent, created_at) VALUES('backend', 'Backend', 'backend', 'component', 1, 1.0)"
    )
    db.close()
    return path


def layout_of(path) -> dict:
    """Tables with their columns, and indexes, as SQLite describes them - however they came about."""
    db = sqlite3.connect(path)
    try:
        tables = [name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        indexes = db.execute("SELECT name, sql FROM sqlite_master WHERE type='index' AND sql IS NOT NULL ORDER BY name")
        return {
            "tables": {name: db.execute(f"PRAGMA table_info({name})").fetchall() for name in tables},
            "indexes": {name: " ".join(sql.split()) for name, sql in indexes},
        }
    finally:
        db.close()


def v1_statement(db: sqlite3.Connection, text: str, *, node: int = 2, status: str = "active", embedded: bool = True) -> int:
    """A statement row as 1.0 wrote it, on the node with that rowid."""
    vector = np.full(384, 0.05, dtype=np.float16).tobytes() if embedded else None
    cursor = db.execute(
        "INSERT INTO statement(node, aspect, aspect_key, value, value_key, text, kind, modality, activity, cardinality, "
        "status, source, created_at, vector) VALUES(?, 'Note', 'note', ?, ?, ?, 'fact', 'valid', 'general', 'multi', ?, 'human', 1.0, ?)",
        (node, text, text.lower(), text, status, vector),
    )
    return cursor.lastrowid


def plans_of(store: SQLiteStore, call) -> list[str]:
    """How SQLite carries out each query a store call sends."""
    sent: list[str] = []
    store._db.set_trace_callback(sent.append)
    try:
        call()
    finally:
        store._db.set_trace_callback(None)
    queries = [sql for sql in sent if sql.lstrip().upper().startswith("SELECT")]
    return [" | ".join(row[3] for row in store._db.execute(f"EXPLAIN QUERY PLAN {query}")) for query in queries]


def plan_of(store: SQLiteStore, call) -> str:
    return plans_of(store, call)[0]


def add_a_column(db: sqlite3.Connection) -> None:
    db.execute("ALTER TABLE node ADD COLUMN color TEXT NOT NULL DEFAULT ''")


def fill_the_column(db: sqlite3.Connection) -> None:
    db.execute("UPDATE node SET color='blue' WHERE id='backend'")


def test_a_new_file_starts_at_the_current_version(tmp_path):
    path = tmp_path / "graph.db"
    SQLiteStore(path).close()
    assert version_of(path) == sqlite_module.SCHEMA_VERSION >= 1


def test_a_file_without_a_number_is_version_1_and_keeps_its_content(old_file):
    assert version_of(old_file) == 0  # 1.0 wrote none
    store = SQLiteStore(old_file)
    assert store.get_node("backend").parent == ROOT_ID
    store.close()
    assert version_of(old_file) == sqlite_module.SCHEMA_VERSION


def test_an_older_file_is_brought_up_step_by_step(old_file, monkeypatch):
    monkeypatch.setattr(sqlite_module, "SCHEMA_VERSION", sqlite_module.SCHEMA_VERSION + 2)
    current = sqlite_module.SCHEMA_VERSION
    monkeypatch.setattr(sqlite_module, "_MIGRATIONS", {**sqlite_module._MIGRATIONS, current - 2: add_a_column, current - 1: fill_the_column})
    store = SQLiteStore(old_file)
    store.create_node(Node("frontend", "Frontend", "component", ROOT_ID))  # the store works on the migrated file
    store.close()
    assert version_of(old_file) == current and "color" in columns_of(old_file, "node")
    db = sqlite3.connect(old_file)
    assert db.execute("SELECT id, color FROM node WHERE id IN ('backend', 'frontend') ORDER BY id").fetchall() == [("backend", "blue"), ("frontend", "")]
    db.close()
    SQLiteStore(old_file).close()  # a current file is opened as it is: no step runs twice
    assert columns_of(old_file, "node").count("color") == 1


def test_a_failing_step_leaves_the_file_as_it_was(old_file, monkeypatch, caplog):
    def broken(db: sqlite3.Connection) -> None:
        db.execute("UPDATE node SET color='red'")
        raise KeyError("no such thing")

    SQLiteStore(old_file).close()
    before = version_of(old_file)
    monkeypatch.setattr(sqlite_module, "SCHEMA_VERSION", before + 2)
    monkeypatch.setattr(sqlite_module, "_MIGRATIONS", {**sqlite_module._MIGRATIONS, before: add_a_column, before + 1: broken})
    with caplog.at_level(logging.ERROR, logger="contextgraph.store"), pytest.raises(StoreError) as caught:
        SQLiteStore(old_file)
    message = str(caught.value)
    assert f"from version {before} to {before + 2}" in message and "KeyError: 'no such thing'" in message and "unchanged" in message
    assert version_of(old_file) == before and "color" not in columns_of(old_file, "node")  # the first step is undone too
    assert [record.exc_info[0] for record in caplog.records] == [KeyError]  # a failed migration is a defect: it leaves a trace
    monkeypatch.undo()
    SQLiteStore(old_file).close()  # and the file still opens with the code that wrote it


def test_a_file_of_a_newer_version_is_refused_and_not_touched(tmp_path):
    path = tmp_path / "graph.db"
    SQLiteStore(path).close()
    newer = sqlite_module.SCHEMA_VERSION + 98
    db = sqlite3.connect(path)
    db.execute(f"PRAGMA user_version={newer}")
    db.execute("PRAGMA journal_mode=DELETE")
    db.close()
    content = path.read_bytes()
    with pytest.raises(StoreError, match=rf"written by a newer ContextGraph \(file version {newer}, this version reads up to {sqlite_module.SCHEMA_VERSION}\)"):
        SQLiteStore(path)
    assert path.read_bytes() == content


# --- the steps from version 1 ---------------------------------------------------------


def test_a_file_brought_up_from_version_1_has_the_layout_of_a_new_one(old_file, tmp_path):
    """Every step writes out what it creates, the schema says what a new file gets: the two must not drift apart."""
    SQLiteStore(old_file).close()
    new_file = tmp_path / "new.db"
    SQLiteStore(new_file).close()
    assert layout_of(old_file) == layout_of(new_file)


def test_version_2_asks_for_what_has_no_vector_without_reading_what_has_one(old_file):
    db = sqlite3.connect(old_file)
    v1_statement(db, "With a vector.")
    bare = v1_statement(db, "Written while the model was away.", embedded=False)
    merged = v1_statement(db, "Merged, and never embedded.", status="merged", embedded=False)
    db.commit()
    db.close()

    store = SQLiteStore(old_file)
    statements, sections = store.missing_vectors(10)
    assert [s.id for s in statements] == [bare, merged] and sections == []
    statement_plan, section_plan = plans_of(store, lambda: store.missing_vectors(10))
    assert "USING INDEX statement_unembedded" in statement_plan and "USING INDEX section_unembedded" in section_plan
    store.close()


def test_version_3_keeps_a_history_from_now_on_and_invents_none_for_before(old_file):
    db = sqlite3.connect(old_file)
    current = v1_statement(db, "We deploy on Tuesdays.")
    earlier = v1_statement(db, "We deploy on Fridays.", status="superseded")
    db.execute("UPDATE statement SET replaced_by=? WHERE id=?", (current, earlier))
    db.commit()
    db.close()

    store = SQLiteStore(old_file)
    assert store.history() == []  # when, by whom and why it was replaced was never written down
    assert (store.get_statement(earlier).status, store.get_statement(earlier).replaced_by) == ("superseded", current)
    store.set_status(earlier, "active", by="Fatih", reason="restored")
    store.set_status(current, "rejected", by="Fatih", reason="it was Fridays after all")
    store.close()

    store = SQLiteStore(old_file)
    assert [(c.statement, c.old_status, c.status, c.by, c.reason) for c in store.history(node="backend")] == [
        (earlier, "superseded", "active", "Fatih", "restored"),
        (current, "active", "rejected", "Fatih", "it was Fridays after all"),
    ]
    plan = plan_of(store, lambda: store.history(node="backend", aspect="Note"))
    assert "INDEX statement_slot (node=? AND aspect_key=?" in plan and "INDEX history_statement (statement=?" in plan
    store.close()


def test_version_4_gives_an_old_file_a_capture_queue(old_file):
    store = SQLiteStore(old_file)
    assert store.pending_captures() == [] and store.counts()["capture_queue"] == 0
    said = store.enqueue_capture(Capture("Said right after the update.", author="Dana"))
    store.close()
    store = SQLiteStore(old_file)
    assert store.pending_captures() == [said]
    store.close()


def test_version_5_takes_the_waiting_checks_along_as_not_failed_yet(old_file):
    db = sqlite3.connect(old_file)
    db.executemany("INSERT INTO check_queue(statement, queued_at) VALUES(?, 1.0)", [(4,), (7,)])
    db.commit()
    db.close()

    store = SQLiteStore(old_file)
    assert store.pending_checks() == [4, 7] and store.parked_checks() == {}
    assert store.fail_check(4, "no JSON", park_after=2) == 1 and store.fail_check(4, "no JSON", park_after=2) == 2
    assert store.pending_checks() == [7] and store.parked_checks() == {4: "no JSON"}
    store.close()


def test_version_6_reads_how_old_conflicts_ended_off_the_notes_1_0_wrote(old_file):
    db = sqlite3.connect(old_file)
    first, second = v1_statement(db, "We deploy on Tuesdays."), v1_statement(db, "We deploy on Fridays.")
    closed = [
        ("resolved", "decided by Fatih Akoglan", second),  # Writer.resolve_conflict
        ("resolved", "settled by #2", first),  # a conflict that had become moot, one statement left
        ("resolved", "settled by #2", None),  # ... none left
        ("resolved", "two values without an explicit change", second),  # decided, nobody named
        ("resolved", "", None),  # closed, nothing known
        ("open", "two values without an explicit change", None),
    ]
    for number, (status, note, winner) in enumerate(closed, 1):
        db.execute("INSERT INTO conflict(id, kind, status, note, winner, created_at) VALUES(?, 'contradiction', ?, ?, ?, 1.0)", (number, status, note, winner))
        db.executemany("INSERT INTO conflict_statement(conflict, statement) VALUES(?, ?)", [(number, first), (number, second)])
    db.execute("INSERT INTO checked_pair(a, b, verdict) VALUES(?, ?, 'incompatible')", (first, second))
    db.commit()
    db.close()

    store = SQLiteStore(old_file)
    assert [(c.outcome, c.decided_by, c.winner, c.assessment) for c in store.list_conflicts(open_only=False)] == [
        ("winner", "Fatih Akoglan", second, ""),
        ("settled", "", first, ""),
        ("settled", "", None, ""),
        ("winner", "", second, ""),
        ("", "", None, ""),
        ("", "", None, ""),
    ]
    assert [(p.a, p.b, p.verdict, p.by, p.at) for p in store.recorded_pairs()] == [(first, second, "incompatible", "checker", 0.0)]
    pair_plan, open_plan = plan_of(store, lambda: store.pair_verdicts(second)), plan_of(store, store.list_conflicts)
    assert "INDEX checked_pair_b" in pair_plan and "SCAN checked_pair" not in pair_plan and "INDEX conflict_open" in open_plan
    store.close()


# --- one process per file -------------------------------------------------------------

#: A second process: opens the graph file it is given, says so, and holds it until its input ends.
HOLDER = "import sys; from contextgraph.store import SQLiteStore; held = SQLiteStore(sys.argv[1]); print('open', flush=True); sys.stdin.read()"


def test_a_graph_file_is_held_by_one_store_at_a_time(tmp_path):
    """Node tree and vector index live in memory: a second store on the file would answer from a stale copy."""
    path = tmp_path / "data" / "graph.db"
    first = SQLiteStore(path)
    with pytest.raises(StoreError, match="already open in this process"):
        SQLiteStore(path)
    first.create_node(Node("backend", "Backend", "component", ROOT_ID))  # the holder is not disturbed
    first.close()
    second = SQLiteStore(path)
    assert second.get_node("backend") is not None
    second.close()
    second.close()  # closing twice is harmless


def test_another_process_cannot_open_a_graph_that_is_in_use(tmp_path):
    path = tmp_path / "data" / "graph.db"
    holder = subprocess.Popen([sys.executable, "-c", HOLDER, str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "open"
        with pytest.raises(StoreError, match=rf"already open in another process \(pid {holder.pid}\)"):
            SQLiteStore(path)
    finally:
        holder.kill()  # no clean exit: a lock that a crash left behind would keep the graph shut for ever
        holder.wait()
        holder.stdin.close()
        holder.stdout.close()
    SQLiteStore(path).close()


def test_a_store_that_cannot_be_opened_does_not_keep_its_file(tmp_path):
    path = tmp_path / "graph.db"
    SQLiteStore(path).close()
    db = sqlite3.connect(path)
    db.execute(f"PRAGMA user_version={sqlite_module.SCHEMA_VERSION + 1}")
    db.close()
    with pytest.raises(StoreError, match="newer ContextGraph"):
        SQLiteStore(path)
    db = sqlite3.connect(path)
    db.execute(f"PRAGMA user_version={sqlite_module.SCHEMA_VERSION}")
    db.close()
    SQLiteStore(path).close()  # not "already open": the failed attempt let go


# --- damaged files ------------------------------------------------------------------


def test_a_cycle_among_the_parents_ends_every_chain_and_subtree(tmp_path):
    """``move_node`` refuses to make one, so only a damaged file has it - and then nothing may walk it for ever."""
    path = tmp_path / "graph.db"
    store = SQLiteStore(path)
    store.create_node(Node("backend", "Backend", "component", ROOT_ID))
    store.create_node(Node("importer", "Importer", "component", "backend"))
    store.create_node(Node("parser", "Parser", "component", "importer"))
    store.close()
    db = sqlite3.connect(path)
    db.execute("UPDATE node SET parent=(SELECT rowid FROM node WHERE id='importer') WHERE id='backend'")
    db.commit()
    db.close()

    store = SQLiteStore(path)
    assert [n.id for n in store.ancestors("importer")] == ["backend"]  # the next one would be the importer again
    assert [n.id for n in store.ancestors("parser")] == ["importer", "backend"]
    assert [n.id for n in store.descendants("backend")] == ["importer", "parser"]
    assert store.descendants(ROOT_ID) == []  # the cycle hangs on nothing
    with pytest.raises(StoreError, match="cycle"):
        store.move_node("importer", "parser")
    store.close()


# --- query plans ---------------------------------------------------------------------


def test_the_statements_of_a_node_are_looked_up_by_the_node(store):
    """Nearly every statement is active. Looking them up by status reads the whole graph - once per node of a chain."""
    note(store, "Deploys happen on Tuesdays.")
    for call in (
        lambda: store.statements_for(["backend"]),
        lambda: store.statements_for(["backend", ROOT_ID], aspect="Note"),
        lambda: store.statements_for(["backend"], aspect="Note", view=""),
        lambda: store.statements_for(["backend"], active_only=False),
    ):
        plan = plan_of(store, call)
        assert "USING INDEX statement_slot (node=?" in plan and "statement_status" not in plan


# --- tuning -----------------------------------------------------------------------


def test_search_text_drops_very_common_terms(store, monkeypatch):
    monkeypatch.setattr(sqlite_module, "COMMON_TERM_DOCS", 2)
    for index in range(4):
        note(store, f"Service note number {index}.")
    rare = note(store, "Service quirk about zebras.")
    assert [h.id for h in store.search_text("service zebras")] == [rare.id]
    assert len(store.search_text("service")) == 5  # alone, a common term is still searched


def test_the_journal_is_cut_back_kind_by_kind(store, monkeypatch):
    """It is a working log and must not grow for ever - but the entries written by the thousand must
    not push out the few that say why a proposal was refused or who merged two nodes."""
    monkeypatch.setattr(sqlite_module, "_JOURNAL_KEEP", 10)
    monkeypatch.setattr(sqlite_module, "_JOURNAL_TRIM_EVERY", 25)
    statement = note(store, "We deploy on Tuesdays.")
    store.set_status(statement.id, "rejected", by="Dana", reason="not true any more")
    store.log("refused", {"reason": "unknown aspect"})
    store.log("node_merged", {"node": "frontend", "into": "web-frontend"})
    for number in range(60):
        store.log("written", {"statement": number})
        if number % 4 == 0:
            store.log("checked", {"new": number})

    def kept(kind: str) -> list[int]:
        return [entry["statement" if kind == "written" else "new"] for entry in reversed(store.journal(kind=kind, limit=1000))]

    # 77 entries were written. At the last look - the 75th - each kind was cut back to its newest ten.
    assert kept("written") == list(range(48, 60)) and kept("checked") == list(range(20, 60, 4))
    assert [entry["reason"] for entry in store.journal(kind="refused")] == ["unknown aspect"]
    assert [entry["into"] for entry in store.journal(kind="node_merged")] == ["web-frontend"]
    assert [(change.by, change.reason) for change in store.history()] == [("Dana", "not true any more")]  # no log: a record
