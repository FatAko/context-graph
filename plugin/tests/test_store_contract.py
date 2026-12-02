"""The GraphStore contract. Any implementation has to pass this file unchanged.

Nothing below knows which implementation it runs against: a second one is
entered in ``STORES`` and gets every test. What only SQLite does - the version of
a file, the lock on it, its tuning - is tested in ``test_store_sqlite.py``.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from conftest import fake_embed
from contextgraph.constants import ROOT_ID, STATUS_ACTIVE, STATUS_MERGED, STATUS_REJECTED, STATUS_SUPERSEDED
from contextgraph.errors import NotFound
from contextgraph.model import (
    ASSESSMENT_COMPATIBLE,
    ASSESSMENT_CONFIRMED,
    ASSESSMENT_DUPLICATE,
    OUTCOME_ALL_HOLD,
    OUTCOME_MERGED,
    OUTCOME_SETTLED,
    OUTCOME_WINNER,
    VERDICT_COMPATIBLE,
    AspectUse,
    Capture,
    Document,
    Edge,
    Node,
    StatementDraft,
    reference_key,
)
from contextgraph.store import HIERARCHY_EDGE, GraphStore, SQLiteStore, StoreError
from contextgraph.text import norm_value

#: name -> how to open a store of that implementation: at a place that outlives it, or (None) in memory.
STORES: dict[str, Callable[[Path | None], GraphStore]] = {
    "sqlite": lambda place: SQLiteStore(place or ":memory:"),
}


@pytest.fixture(params=sorted(STORES))
def open_store(request) -> Callable[[Path | None], GraphStore]:
    return STORES[request.param]


@pytest.fixture
def store(open_store):
    opened = open_store(None)
    yield opened
    opened.close()


@pytest.fixture
def world(store):
    """global > northstar > (frontend, backend > importer), team > anna."""
    for node in (
        Node("northstar", "Northstar Platform", "project", ROOT_ID, aliases=("NSP",), scaffold=True),
        Node("frontend", "Frontend", "component", "northstar"),
        Node("backend", "Backend", "component", "northstar"),
        Node("importer", "Bestell-Importer", "component", "backend", aliases=("Order Importer",)),
        Node("team", "Team", "area", "northstar", scaffold=True),
        Node("anna", "Anna Müller", "person", "team"),
    ):
        store.create_node(node)
    return store


def say(store, node, aspect, value, text=None, **more):
    text = text or f"{aspect} of {node} is {value}."
    draft = StatementDraft(
        node=node, aspect=aspect, value=value, text=text, value_key=norm_value(value), **more
    )
    return store.add_statement(draft, fake_embed([text])[0])


# --- nodes ---------------------------------------------------------------------


def test_root_exists_and_is_the_end_of_every_chain(world):
    root = world.get_node(ROOT_ID)
    assert root is not None and root.parent is None and root.type == "global"
    assert [n.id for n in world.ancestors("importer")] == ["backend", "northstar", ROOT_ID]
    assert world.ancestors(ROOT_ID) == []


def test_create_and_get_node(world):
    node = world.get_node("importer")
    assert (node.name, node.type, node.parent) == ("Bestell-Importer", "component", "backend")
    assert node.aliases == ("Order Importer",) and node.created_at > 0
    assert world.get_node("nope") is None


def test_create_node_refuses_bad_input(world):
    with pytest.raises(StoreError, match="already exists"):
        world.create_node(Node("frontend", "Other", "component", "northstar"))
    with pytest.raises(StoreError, match="invalid node id"):
        world.create_node(Node("Front End", "X", "component", "northstar"))
    with pytest.raises(NotFound, match="unknown node 'ghost'"):
        world.create_node(Node("orphan", "Orphan", "component", "ghost"))
    with pytest.raises(StoreError, match="needs a name"):
        world.create_node(Node("blank", "  ", "component", "northstar"))


def test_find_nodes_by_name_alias_pattern_and_type(world):
    assert [n.id for n in world.find_nodes(name="bestell importer")] == ["importer"]
    assert [n.id for n in world.find_nodes(name="ANNA MUELLER")] == ["anna"]
    assert world.find_nodes(name="Order Importer") == []
    assert [n.id for n in world.find_nodes(alias="order importer")] == ["importer"]
    assert [n.id for n in world.find_nodes(alias="nsp")] == ["northstar"]
    assert [n.id for n in world.find_nodes(pattern="^(front|back)end$")] == ["frontend", "backend"]
    assert [n.id for n in world.find_nodes(pattern="end", type="component", limit=1)] == ["frontend"]
    assert [n.id for n in world.find_nodes(type="person")] == ["anna"]
    with pytest.raises(StoreError, match="invalid pattern"):
        world.find_nodes(pattern="(")


def test_lookup_finds_names_aliases_and_ids(world):
    found = world.lookup(["bestell importer", "order importer", "nsp", "anna muller", "importer", "missing"])
    assert {key: [n.id for n in nodes] for key, nodes in found.items()} == {
        "bestell importer": ["importer"],
        "order importer": ["importer"],
        "nsp": ["northstar"],
        "anna muller": ["anna"],
        "importer": ["importer"],
    }


def test_same_name_under_different_parents(world):
    world.create_node(Node("fe-tests", "Tests", "component", "frontend"))
    world.create_node(Node("be-tests", "Tests", "component", "backend"))
    assert [n.id for n in world.find_nodes(name="tests")] == ["fe-tests", "be-tests"]


def test_update_node_keeps_identity_and_reindexes(world):
    statement = say(world, "frontend", "Framework", "React", "We build it with React.")
    renamed = world.update_node("frontend", name="Web Client", aliases=["Frontend", "UI"], description="The SPA.")
    assert renamed.id == "frontend" and renamed.name == "Web Client"
    assert renamed.aliases == ("Frontend", "UI") and renamed.description == "The SPA."
    assert [n.id for n in world.find_nodes(name="web client")] == ["frontend"]
    assert world.find_nodes(name="frontend") == []
    assert [n.id for n in world.find_nodes(alias="ui")] == ["frontend"]
    assert [h.id for h in world.search_text("web client")] == [statement.id]
    assert world.get_statement(statement.id).node == "frontend"


def test_alias_equal_to_name_is_dropped(world):
    node = world.update_node("backend", aliases=["backend", "BE", "be"])
    assert node.aliases == ("BE",)


def test_move_node_takes_the_subtree_along(world):
    world.move_node("backend", "frontend")
    assert [n.id for n in world.ancestors("importer")] == ["backend", "frontend", "northstar", ROOT_ID]
    assert [n.id for n in world.children("northstar")] == ["frontend", "team"]
    assert {n.id for n in world.descendants("frontend")} == {"backend", "importer"}


def test_move_node_refuses_cycles_and_root(world):
    with pytest.raises(StoreError, match="cycle"):
        world.move_node("backend", "importer")
    with pytest.raises(StoreError, match="cycle"):
        world.move_node("backend", "backend")
    with pytest.raises(StoreError, match="root cannot be moved"):
        world.move_node(ROOT_ID, "northstar")
    with pytest.raises(NotFound, match="unknown node"):
        world.move_node("backend", "ghost")


def test_mark_unassigned_and_filters(world):
    world.mark_unassigned("importer")
    assert [n.id for n in world.nodes(unassigned=True)] == ["importer"]
    world.mark_unassigned("importer", False)
    assert world.nodes(unassigned=True) == []
    assert {n.id for n in world.nodes(scaffold=True)} == {ROOT_ID, "northstar", "team"}
    assert [n.id for n in world.nodes(type="component")] == ["frontend", "backend", "importer"]


def test_descendants_are_breadth_first(world):
    assert [n.id for n in world.descendants("northstar")] == ["frontend", "backend", "team", "importer", "anna"]
    assert world.descendants("anna") == []


def test_remove_empty_node_only_when_nothing_hangs_on_it(world):
    say(world, "frontend", "Framework", "React")
    assert world.remove_empty_node("frontend") is False  # has a statement
    assert world.remove_empty_node("backend") is False  # has a child
    assert world.remove_empty_node(ROOT_ID) is False
    assert world.remove_empty_node("importer") is True
    assert world.get_node("importer") is None and world.lookup(["order importer"]) == {}
    assert world.remove_empty_node("backend") is True
    assert world.remove_empty_node("ghost") is False


def test_node_load_counts_statements_of_any_status_and_documents(world):
    first = say(world, "backend", "Database", "MySQL")
    say(world, "backend", "Database", "PostgreSQL")
    world.set_status(first.id, STATUS_SUPERSEDED)
    world.put_document(Document("doc/backend.md", "Backend", "# Backend\ntext", node="backend"), [("", "text")])
    assert world.node_load(["backend", "frontend"]) == {"backend": 3, "frontend": 0}


# --- one thing, one node: what a person does to a node afterwards ---------------------


def journaled(store, kind):
    """The journal entries of a kind, oldest first, without their number and time."""
    return [{k: v for k, v in entry.items() if k not in ("id", "at", "kind")} for entry in reversed(store.journal(kind=kind))]


def test_aliases_can_be_given_and_taken_back_after_a_node_was_created(world):
    statement = say(world, "frontend", "Framework", "React", "We build it with React.")
    assert world.add_alias("frontend", "Web App", by="Dana").aliases == ("Web App",)
    assert world.add_alias("frontend", " SPA ").aliases == ("SPA", "Web App")
    assert [n.id for n in world.find_nodes(alias="web app")] == ["frontend"] and "frontend" in {n.id for n in world.lookup(["spa"])["spa"]}
    assert [h.id for h in world.search_text("spa")] == [statement.id]  # what is searched knows the new name at once
    # A name the node is known under already - an alias in another spelling, its own name - changes nothing.
    assert world.add_alias("frontend", "web-app").aliases == ("SPA", "Web App")
    assert world.add_alias("frontend", "FRONTEND").aliases == ("SPA", "Web App")
    assert journaled(world, "alias_added") == [
        {"node": "frontend", "alias": "Web App", "by": "Dana"},
        {"node": "frontend", "alias": "SPA", "by": ""},
    ]

    assert world.remove_alias("frontend", "spa", by="Dana").aliases == ("Web App",)
    assert world.search_text("spa") == [] and world.lookup(["spa"]) == {}
    assert journaled(world, "alias_removed") == [{"node": "frontend", "alias": "SPA", "by": "Dana"}]
    with pytest.raises(NotFound, match="node 'frontend' has no alias 'spa'"):
        world.remove_alias("frontend", "spa")
    with pytest.raises(NotFound, match="unknown node 'ghost'"):
        world.add_alias("ghost", "Spook")
    with pytest.raises(StoreError, match="needs at least one letter or digit"):
        world.add_alias("frontend", "?!")
    for by_hand in (lambda: world.add_alias("team", "Crew"), lambda: world.remove_alias("northstar", "NSP")):
        with pytest.raises(StoreError, match=r"is a scaffold node: its name and aliases are set in scaffold\.yaml"):
            by_hand()
    assert world.get_node("northstar").aliases == ("NSP",)


def test_a_node_can_be_renamed_and_is_still_found_under_its_old_name(world):
    statement = say(world, "frontend", "Framework", "React", "We build it with React.")
    world.add_alias("frontend", "UI")
    renamed = world.rename_node("frontend", " Web Client ", by="Dana")
    assert (renamed.id, renamed.name, renamed.aliases, renamed.parent) == ("frontend", "Web Client", ("Frontend", "UI"), "northstar")
    assert [n.id for n in world.find_nodes(name="web client")] == ["frontend"] and world.find_nodes(name="frontend") == []
    assert [n.id for n in world.find_nodes(alias="Frontend")] == ["frontend"]
    assert [h.id for h in world.search_text("web client")] == [statement.id] and world.get_statement(statement.id).node == "frontend"
    assert world.rename_node("frontend", "Web Client") == renamed  # it has that name: nothing happens, nothing is noted
    back = world.rename_node("frontend", "UI")  # one of its aliases becomes the name
    assert (back.name, back.aliases) == ("UI", ("Frontend", "Web Client"))
    assert journaled(world, "node_renamed") == [
        {"node": "frontend", "from": "Frontend", "to": "Web Client", "by": "Dana"},
        {"node": "frontend", "from": "Web Client", "to": "UI", "by": ""},
    ]
    with pytest.raises(StoreError, match="needs a name"):
        world.rename_node("frontend", "  ")
    with pytest.raises(StoreError, match="'Team' is a scaffold node"):
        world.rename_node("team", "People")
    with pytest.raises(NotFound, match="unknown node 'ghost'"):
        world.rename_node("ghost", "Spook")


@pytest.fixture
def twins(world):
    """The importer exists twice: 'order-import' below the frontend is the same thing as 'importer'."""
    world.create_node(Node("order-import", "Order Import", "component", "frontend", aliases=("OI",)))
    world.create_node(Node("parser", "Parser", "component", "order-import"))
    return world


def test_merging_a_node_moves_what_it_carried_and_leaves_its_names_behind(twins):
    world = twins
    own = say(world, "importer", "Language", "Python", "The importer is written in Python.")
    moved = say(world, "order-import", "Owner", "Anna", "Anna owns the order import.")
    gone = say(world, "order-import", "Language", "Go", "The order import is written in Go.")
    world.set_status(gone.id, STATUS_REJECTED)
    world.add_edge(Edge("order-import", "OWNED_BY", "anna", moved.id))
    put(world, "docs/import.md", "How the order import runs at night.", node="order-import")
    section = world.sections_of("docs/import.md")[0]
    waiting = world.enqueue_capture(Capture("The order import runs at night.", focus="order-import"))

    merged = world.merge_node("order-import", "importer", by="Dana")
    assert merged == world.get_node("importer") and world.get_node("order-import") is None
    assert merged.aliases == ("OI", "Order Import", "Order Importer")  # its name and alias; its id reads like the name
    assert {key: [n.id for n in nodes] for key, nodes in world.lookup(["oi", "order import", "order importer"]).items()} == {
        "oi": ["importer"],
        "order import": ["importer"],
        "order importer": ["importer"],
    }
    assert [s.id for s in world.statements_for(["importer"], active_only=False)] == [own.id, moved.id, gone.id]
    assert world.get_statement(gone.id).status == STATUS_REJECTED  # as it was: a merge changes no status
    assert [(c.statement, c.status) for c in world.history(node="importer")] == [(gone.id, STATUS_REJECTED)]  # its past came along
    # Each is found under every name of the one node now: what was moved under the name it came to, the rest under the one that came.
    assert {h.id for h in world.search_text("bestell")} == {own.id, moved.id} == {h.id for h in world.search_text("oi")}
    by_meaning = world.search_vector(fake_embed([moved.text])[0], scope=["importer"])
    assert by_meaning[0].id == moved.id and world.search_vector(fake_embed([moved.text])[0], scope=["frontend"]) == []
    assert world.get_node("parser").parent == "importer" and [n.id for n in world.children("importer")] == ["parser"]
    assert [n.id for n in world.ancestors("parser")] == ["importer", "backend", "northstar", ROOT_ID]
    assert [(e.source, e.type, e.target, e.statement) for e in world.edges_of(["importer"])] == [("importer", "OWNED_BY", "anna", moved.id)]
    assert world.get_document("docs/import.md").node == "importer"
    assert [h.id for h in world.search_documents(vector=fake_embed(["order import at night"])[0], scope=["importer"])] == [section.id]
    assert world.pending_captures() == [Capture(waiting.text, focus="importer", said_at=waiting.said_at, id=waiting.id)]
    assert world.node_load(["importer", "frontend"]) == {"importer": 4, "frontend": 0}
    assert journaled(world, "node_merged") == [
        {"node": "order-import", "name": "Order Import", "into": "importer", "by": "Dana", "statements": 2, "documents": 1, "children": 1, "edges": 1, "rekeyed": 0}
    ]


def test_merging_keeps_values_that_name_the_node_comparable_and_drops_what_points_at_itself(twins):
    world = twins

    def refers(node, aspect, value, targets, edge):
        text = f"{aspect} of {node}: {value}."
        draft = StatementDraft(node=node, aspect=aspect, value=value, text=text, value_key=reference_key(targets))
        statement = world.add_statement(draft, fake_embed([text])[0])
        for target in targets:
            world.add_edge(Edge(node, edge, target, statement.id))
        return statement

    one = refers("backend", "Uses", "Order Import", ["order-import"], "USES")
    other = refers("backend", "Uses", "Bestell-Importer", ["importer"], "USES")
    both = refers("frontend", "Uses", "Order Import and the importer", ["importer", "order-import"], "USES")
    loop = refers("order-import", "Depends On", "Bestell-Importer", ["importer"], "DEPENDS_ON")
    # A text that happens to read like the id of the node: it names no node, so its key is none of the merge's business.
    by_chance = world.add_statement(StatementDraft(node="frontend", aspect="Note", value="order-import", text="x", value_key="order-import"))
    assert one.value_key == "order-import" and both.value_key == "importer|order-import"

    world.merge_node("order-import", "importer", reference_aspects=["uses", "Depends On"])
    keys = {s.id: s.value_key for s in world.get_statements([one.id, other.id, both.id, loop.id, by_chance.id])}
    assert keys == {one.id: "importer", other.id: "importer", both.id: "importer", loop.id: "importer", by_chance.id: "order-import"}
    assert [(e.source, e.type, e.target, e.statement) for e in world.edges_of(["importer"])] == [
        ("backend", "USES", "importer", one.id),
        ("backend", "USES", "importer", other.id),
        ("frontend", "USES", "importer", both.id),  # it named both: one edge is left, not two
    ]  # and the importer does not depend on itself
    noted = journaled(world, "node_merged")[0]
    assert (noted["statements"], noted["children"], noted["edges"], noted["rekeyed"]) == (1, 1, 1, 2)


def test_a_node_can_be_merged_into_one_that_hangs_below_it(twins):
    world = twins
    statement = say(world, "order-import", "Language", "Go")
    world.create_node(Node("lexer", "Lexer", "component", "parser"))
    merged = world.merge_node("order-import", "parser")
    assert merged.parent == "frontend" and world.get_node("order-import") is None  # it takes the place of what it replaces
    assert [n.id for n in world.ancestors("lexer")] == ["parser", "frontend", "northstar", ROOT_ID]
    assert [s.id for s in world.statements_for(["parser"])] == [statement.id]
    assert merged.aliases == ("OI", "Order Import")


def test_what_cannot_be_merged_and_what_a_failed_merge_leaves_behind(twins):
    world = twins
    statement = say(world, "order-import", "Language", "Go", "The order import is written in Go.")
    for refused, message in (
        (lambda: world.merge_node("team", "frontend"), "'Team' is a scaffold node and is never merged away"),
        (lambda: world.merge_node(ROOT_ID, "frontend"), "is a scaffold node and is never merged away"),
        (lambda: world.merge_node("importer", "importer"), "cannot be merged into itself"),
    ):
        with pytest.raises(StoreError, match=message):
            refused()
    for unknown in (lambda: world.merge_node("ghost", "importer"), lambda: world.merge_node("importer", "ghost")):
        with pytest.raises(NotFound, match="unknown node 'ghost'"):
            unknown()

    with pytest.raises(RuntimeError), world.transaction():
        world.merge_node("order-import", "importer")
        raise RuntimeError("boom")
    assert world.get_node("order-import").aliases == ("OI",) and world.get_node("importer").aliases == ("Order Importer",)
    assert world.get_node("parser").parent == "order-import" and world.get_statement(statement.id).node == "order-import"
    assert [h.id for h in world.search_vector(fake_embed([statement.text])[0], scope=["order-import"])] == [statement.id]
    assert world.journal(kind="node_merged") == []

    into_scaffold = world.merge_node("order-import", "team")  # allowed - but a scaffold node has its names from its file
    assert into_scaffold.aliases == () and world.get_statement(statement.id).node == "team"
    assert world.lookup(["order import"]) == {}


# --- statements ------------------------------------------------------------------


def test_add_and_get_statement(world):
    stored = say(
        world, "importer", "Status", "In Progress", "The importer is in progress.",
        view="Jira", kind="fact", modality="valid", activity="organization", revision=True,
        cardinality="single", source="human", author="anna", session="s1",
    )  # fmt: skip
    again = world.get_statement(stored.id)
    assert again == stored
    assert (again.node, again.label, again.value, again.value_key) == ("importer", "Status (Jira)", "In Progress", "in progress")
    assert again.active and again.human and again.revision and again.cardinality == "single"
    assert world.get_statement(9999) is None
    with pytest.raises(NotFound, match="unknown node"):
        say(world, "ghost", "Status", "x")


def test_get_statements_keeps_order_and_skips_unknown(world):
    a = say(world, "frontend", "Framework", "React")
    b = say(world, "backend", "Database", "PostgreSQL")
    assert [s.id for s in world.get_statements([b.id, 4711, a.id, b.id])] == [b.id, a.id]


def test_statement_ids_rise_with_the_order_of_writing(world):
    """The checker reads "older" off the id, and the check queue is worked off by it."""
    first = say(world, "backend", "Database", "MySQL")
    with pytest.raises(RuntimeError), world.transaction():
        say(world, "backend", "Database", "Oracle")
        raise RuntimeError("never written")
    second = say(world, "frontend", "Framework", "React", status=STATUS_REJECTED)
    third = say(world, "backend", "Database", "PostgreSQL")
    assert first.id < second.id < third.id
    assert [s.id for s in world.statements_for(None, active_only=False)] == [first.id, second.id, third.id]


def test_statements_for_filters_by_node_status_and_slot(world):
    a = say(world, "backend", "Database", "MySQL")
    b = say(world, "backend", "Database", "PostgreSQL")
    c = say(world, "backend", "Status", "done", view="Jira")
    d = say(world, "importer", "Database", "SQLite")
    world.set_status(a.id, STATUS_SUPERSEDED, replaced_by=b.id)
    assert [s.id for s in world.statements_for(["backend"])] == [b.id, c.id]
    assert [s.id for s in world.statements_for(["backend"], active_only=False)] == [a.id, b.id, c.id]
    assert [s.id for s in world.statements_for(["backend", "importer"], aspect="database")] == [b.id, d.id]
    assert [s.id for s in world.statements_for(["backend"], aspect="Status", view="jira")] == [c.id]
    assert world.statements_for(["backend"], aspect="Status", view="") == []
    assert [s.id for s in world.statements_for(None)] == [b.id, c.id, d.id]
    assert world.statements_for([]) == []


def test_nothing_is_deleted_only_the_status_changes(world):
    old = say(world, "backend", "Database", "MySQL")
    new = say(world, "backend", "Database", "PostgreSQL")
    replaced = world.set_status(old.id, STATUS_SUPERSEDED, replaced_by=new.id)
    assert (replaced.status, replaced.replaced_by, replaced.text) == (STATUS_SUPERSEDED, new.id, old.text)
    assert world.get_statement(old.id).value == "MySQL"
    with pytest.raises(StoreError, match="unknown status"):
        world.set_status(new.id, "deleted")
    with pytest.raises(NotFound, match="unknown statement"):
        world.set_status(4711, STATUS_REJECTED)


def test_status_change_leaves_the_indexes_at_once_and_restore_returns(world):
    statement = say(world, "backend", "Database", "PostgreSQL", "The backend stores data in PostgreSQL.")
    vector = fake_embed(["The backend stores data in PostgreSQL."])[0]
    world.add_edge(Edge("backend", "USES", "importer", statement.id))
    assert [h.id for h in world.search_text("postgresql")] == [statement.id]
    assert [h.id for h in world.search_vector(vector)] == [statement.id]

    world.set_status(statement.id, STATUS_REJECTED)
    assert world.search_text("postgresql") == [] and world.search_vector(vector) == []
    assert world.similarities(vector, [statement.id]) == {}
    assert world.edges_of(["backend"]) == []

    restored = world.set_status(statement.id, STATUS_ACTIVE)
    assert restored.status == STATUS_ACTIVE and restored.replaced_by is None
    assert [h.id for h in world.search_text("postgresql")] == [statement.id]
    assert world.search_vector(vector)[0].score == pytest.approx(1.0, abs=1e-3)
    assert len(world.edges_of(["backend"])) == 1


def test_inactive_statements_are_never_indexed(world):
    draft = StatementDraft(node="backend", aspect="Database", value="Oracle", text="Oracle was discussed.", status="merged")
    stored = world.add_statement(draft, fake_embed(["Oracle was discussed."])[0])
    assert stored.status == "merged" and world.search_text("oracle") == []
    assert world.search_vector(fake_embed(["Oracle was discussed."])[0]) == []


# --- history -----------------------------------------------------------------------


def told(change):
    """A history entry without its number and time."""
    return (change.statement, change.old_status, change.status, change.replaced_by, change.by, change.reason, change.caused_by, change.conflict)


def test_every_status_change_is_recorded_with_who_why_and_what_caused_it(world):
    old = say(world, "backend", "Database", "MySQL")
    new = say(world, "backend", "Database", "PostgreSQL")
    before = time.time()
    world.set_status(old.id, STATUS_SUPERSEDED, replaced_by=new.id, by="agent", reason="explicit change", caused_by=new.id)
    conflict = world.open_conflict("contradiction", [old.id, new.id])
    world.set_status(new.id, STATUS_REJECTED, by="Fatih", reason="decided for MySQL", conflict=conflict.id)
    world.set_status(old.id, STATUS_ACTIVE, by="Fatih", reason="restored")
    world.set_status(new.id, STATUS_MERGED, replaced_by=old.id)  # nobody named: recorded as unknown, but recorded

    assert [told(c) for c in world.history(statement=old.id)] == [
        (old.id, STATUS_ACTIVE, STATUS_SUPERSEDED, new.id, "agent", "explicit change", new.id, None),
        (old.id, STATUS_SUPERSEDED, STATUS_ACTIVE, None, "Fatih", "restored", None, None),
    ]
    assert [told(c) for c in world.history(statement=new.id)] == [
        (new.id, STATUS_ACTIVE, STATUS_REJECTED, None, "Fatih", "decided for MySQL", None, conflict.id),
        (new.id, STATUS_REJECTED, STATUS_MERGED, old.id, "", "", None, None),
    ]
    everything = world.history()
    assert [c.id for c in everything] == sorted(c.id for c in everything) and len(everything) == 4  # oldest first
    assert all(before <= c.at <= time.time() for c in everything)
    assert world.history(statement=4711) == []


def test_a_call_that_changes_nothing_leaves_no_entry_and_a_failed_one_neither(world):
    statement = say(world, "backend", "Database", "MySQL")
    world.set_status(statement.id, STATUS_ACTIVE, by="Fatih", reason="restored")
    assert world.history() == []
    world.set_status(statement.id, STATUS_REJECTED, by="Fatih")
    world.set_status(statement.id, STATUS_REJECTED, by="agent")  # it is rejected already
    with pytest.raises(RuntimeError), world.transaction():
        world.set_status(statement.id, STATUS_ACTIVE, by="agent")
        raise RuntimeError("boom")
    assert [(c.status, c.by) for c in world.history()] == [(STATUS_REJECTED, "Fatih")]
    other = say(world, "backend", "Database", "PostgreSQL")
    world.set_status(statement.id, STATUS_REJECTED, replaced_by=other.id, by="agent")  # the same status, pointing elsewhere
    assert [(c.old_status, c.status, c.replaced_by, c.by) for c in world.history()][1:] == [
        (STATUS_REJECTED, STATUS_REJECTED, other.id, "agent")
    ]


def test_a_statement_written_in_another_status_than_active_starts_its_history_with_that(world):
    kept = say(world, "backend", "Database", "PostgreSQL")
    twin = StatementDraft(node="backend", aspect="Database", value="Postgres", text="We use Postgres.", status="merged", replaced_by=kept.id, created_at=1_800_000_000.0)
    stored = world.add_statement(twin, by="Dana", reason="says the same as an existing statement")
    (written,) = world.history(statement=stored.id)
    assert told(written) == (stored.id, "", STATUS_MERGED, kept.id, "Dana", "says the same as an existing statement", None, None)
    assert written.at == 1_800_000_000.0  # it happened when the statement was made
    assert world.history(statement=kept.id) == []  # written as active: the statement itself is the record


def test_history_of_a_node_and_of_a_slot(world):
    mysql = say(world, "backend", "Database", "MySQL")
    postgres = say(world, "backend", "Database", "PostgreSQL")
    jira = say(world, "backend", "Status", "open", view="Jira")
    plan = say(world, "backend", "Status", "open", view="Plan")
    elsewhere = say(world, "importer", "Database", "SQLite")
    world.set_status(mysql.id, STATUS_SUPERSEDED, replaced_by=postgres.id, caused_by=postgres.id)
    world.set_status(jira.id, STATUS_REJECTED)
    world.set_status(elsewhere.id, STATUS_REJECTED)
    world.set_status(plan.id, STATUS_REJECTED)
    world.set_status(mysql.id, STATUS_ACTIVE)

    def of(**where):
        return [(c.statement, c.status) for c in world.history(**where)]

    backend = [(mysql.id, STATUS_SUPERSEDED), (jira.id, STATUS_REJECTED), (plan.id, STATUS_REJECTED), (mysql.id, STATUS_ACTIVE)]
    assert of(node="backend") == backend and of(node="importer") == [(elsewhere.id, STATUS_REJECTED)]
    assert of(node="backend", aspect="database") == [(mysql.id, STATUS_SUPERSEDED), (mysql.id, STATUS_ACTIVE)]
    assert of(node="backend", aspect="Status") == [(jira.id, STATUS_REJECTED), (plan.id, STATUS_REJECTED)]
    assert of(node="backend", aspect="Status", view="jira") == [(jira.id, STATUS_REJECTED)]
    assert of(node="backend", aspect="Status", view="") == [] and of(node="ghost") == [] and of(node="frontend") == []
    assert of(aspect="Database") == [(mysql.id, STATUS_SUPERSEDED), (elsewhere.id, STATUS_REJECTED), (mysql.id, STATUS_ACTIVE)]
    assert of(node="backend", limit=2) == backend[-2:]  # the latest ones, still oldest first
    assert of(statement=mysql.id, node="importer") == []  # every condition has to hold


# --- search ----------------------------------------------------------------------


def test_search_text_ranks_and_respects_scope(world):
    a = say(world, "frontend", "Indentation", "2 spaces", "Use 2 spaces for indentation in the frontend.")
    b = say(world, "importer", "Indentation", "4 spaces", "Indentation is 4 spaces in the importer.")
    say(world, "backend", "Database", "PostgreSQL", "The backend uses PostgreSQL.")
    assert {h.id for h in world.search_text("indentation spaces")} == {a.id, b.id}
    assert [h.id for h in world.search_text("indentation spaces", scope=["importer", "backend"])] == [b.id]
    assert world.search_text("indentation", scope=[]) == []
    assert world.search_text("the of and") == []
    hits = world.search_text("importer indentation")
    assert hits[0].id == b.id and hits[0].score > 0


def test_one_scoped_search_leaves_nothing_behind_for_the_next(world):
    """The nodes one request is restricted to must not widen what the next request may see."""
    a = say(world, "frontend", "Indentation", "2 spaces", "Use 2 spaces for indentation in the frontend.")
    b = say(world, "importer", "Indentation", "4 spaces", "Indentation is 4 spaces in the importer.")
    assert [h.id for h in world.search_text("indentation", scope=["frontend"])] == [a.id]
    assert [h.id for h in world.search_text("indentation", scope=["importer"])] == [b.id]
    put(world, "docs/frontend.md", "Indentation rules of the frontend.", node="frontend")
    put(world, "docs/importer.md", "Indentation rules of the importer.", node="importer")
    frontend, importer = (world.sections_of(key)[0].id for key in ("docs/frontend.md", "docs/importer.md"))
    assert [h.id for h in world.search_documents(query="indentation", scope=["frontend"])] == [frontend]
    assert [h.id for h in world.search_documents(query="indentation", scope=["importer"])] == [importer]
    assert [h.id for h in world.search_text("indentation", scope=["frontend"])] == [a.id]  # nor from a document search


def test_search_text_matches_the_node_context(world):
    statement = say(world, "importer", "Owner", "Anna", "Anna is responsible.")
    assert [h.id for h in world.search_text("Bestell-Importer")] == [statement.id]
    assert [h.id for h in world.search_text("order importer owner")] == [statement.id]


def test_search_text_handles_identifiers_umlauts_and_expansion(world):
    a = say(world, "backend", "Note", "E-4711", "Fehler E-4711 tritt beim Überschreiben der Größe auf.")
    b = say(world, "backend", "Note", "max_retry", "Set MAX_RETRY to 3.")
    assert [h.id for h in world.search_text("what is e-4711?")] == [a.id]
    assert [h.id for h in world.search_text("groesse ueberschreiben")] == []  # digraphs are not folded in text
    assert [h.id for h in world.search_text("Größe")] == [a.id]
    assert [h.id for h in world.search_text("GROSSE")] == [a.id]
    assert [h.id for h in world.search_text("max_retry")] == [b.id]
    assert [h.id for h in world.search_text("unrelated words", expand=["MAX_RETRY"])] == [b.id]


def test_search_text_survives_a_pasted_wall_of_text(world):
    wanted = say(world, "backend", "Note", "x", "The zebra crossing needs repainting.")
    wall = "zebra " + " ".join(f"word{i}" for i in range(5000))
    assert [h.id for h in world.search_text(wall)] == [wanted.id]


def test_search_vector_orders_by_similarity_and_respects_scope(world):
    a = say(world, "frontend", "Note", "a", "tabs versus spaces debate")
    b = say(world, "backend", "Note", "b", "database migration plan")
    query = fake_embed(["spaces debate"])[0]
    hits = world.search_vector(query)
    assert [h.id for h in hits] == [a.id, b.id] and hits[0].score > hits[1].score
    assert [h.id for h in world.search_vector(query, scope=["backend"])] == [b.id]
    assert world.search_vector(query, scope=["team"]) == []
    assert [h.id for h in world.search_vector(query, limit=1)] == [a.id]


def test_search_vector_breaks_ties_by_id(world):
    ids = [say(world, "backend", "Note", str(i), "identical text").id for i in range(5)]
    hits = world.search_vector(fake_embed(["identical text"])[0], limit=3)
    assert [h.id for h in hits] == ids[:3]


def test_vector_search_holds_more_statements_than_it_started_with_room_for(world):
    """A graph outgrows whatever room its vector search began with; no vector may get lost on the way."""
    with world.transaction():
        written = [
            say(world, "frontend" if number == 0 else "backend", "Note", str(number), f"alpha{number} beta{number}")
            for number in range(1100)
        ]
    first, last = written[0], written[-1]
    for statement in (first, written[600], last):
        hits = world.search_vector(fake_embed([statement.text])[0], limit=1)
        assert [h.id for h in hits] == [statement.id] and hits[0].score == pytest.approx(1.0, abs=1e-3)
    assert [h.id for h in world.search_vector(fake_embed([last.text])[0], scope=["frontend"])] == [first.id]
    assert set(world.similarities(fake_embed([last.text])[0], [first.id, last.id])) == {first.id, last.id}
    world.set_status(first.id, STATUS_REJECTED)  # the last vector takes the freed place: it must still be found
    assert [h.id for h in world.search_vector(fake_embed([last.text])[0], limit=1)] == [last.id]
    assert world.search_vector(fake_embed([first.text])[0], scope=["frontend"]) == []


def test_similarities_and_term_statistics(world):
    a = say(world, "backend", "Note", "a", "alpha beta")
    b = say(world, "backend", "Note", "b", "alpha gamma")
    scores = world.similarities(fake_embed(["alpha beta"])[0], [a.id, b.id, 999])
    assert set(scores) == {a.id, b.id} and scores[a.id] > scores[b.id]
    total, frequencies = world.term_statistics(["alpha", "beta", "delta"])
    assert total == 2 and frequencies == {"alpha": 2, "beta": 1}


def test_a_statement_without_a_vector_is_left_out_of_every_similarity(world):
    """Left out, not scored 0: "cannot be compared" must not read as "is not similar"."""
    with_vector = say(world, "backend", "Note", "a", "alpha beta")
    draft = StatementDraft(node="backend", aspect="Note", value="b", text="alpha beta")
    without = world.add_statement(draft)
    query = fake_embed(["alpha beta"])[0]
    assert set(world.similarities(query, [with_vector.id, without.id])) == {with_vector.id}
    assert [h.id for h in world.search_vector(query)] == [with_vector.id]
    assert {h.id for h in world.search_text("alpha")} == {with_vector.id, without.id}  # full text does not need one


def test_aspect_usage_and_counts(world):
    say(world, "backend", "Database", "PostgreSQL")
    say(world, "importer", "Database", "SQLite")
    say(world, "backend", "Cache Layer", "Redis", free_aspect=True)
    rejected = say(world, "backend", "Cache Layer", "Memcached", free_aspect=True)
    world.set_status(rejected.id, STATUS_REJECTED)
    database = AspectUse("Database", "", statements=2, free=0, examples=("SQLite", "PostgreSQL"))
    cache = AspectUse("Cache Layer", "", statements=1, free=1, examples=("Redis",))
    assert world.aspect_usage() == [database, cache] and cache.label == "Cache Layer"
    assert world.aspect_usage(limit=1) == [database]
    # Which aspects are declared is the caller's knowledge; names are compared as everywhere else.
    assert world.aspect_usage(except_aspects=["database"]) == [cache]
    say(world, "importer", "Status", "open", view="Jira")
    assert [(use.label, use.statements) for use in world.aspect_usage(except_aspects=["Database", "cache-layer"])] == [("Status (Jira)", 1)]
    counts = world.counts()
    assert counts["nodes"] == 6 and counts["statements_active"] == 4 and counts["statements_rejected"] == 1
    assert counts["conflicts_open"] == 0 and counts["unassigned"] == 0


# --- edges -----------------------------------------------------------------------


def test_edges_are_deduplicated_and_directional(world):
    statement = say(world, "importer", "Owner", "Anna")
    first = world.add_edge(Edge("importer", "OWNED_BY", "anna", statement.id))
    second = world.add_edge(Edge("importer", "OWNED_BY", "anna", statement.id))
    assert first.id == second.id
    assert [(e.source, e.type, e.target) for e in world.edges_of(["anna"])] == [("importer", "OWNED_BY", "anna")]
    assert world.edges_of(["anna"], direction="out") == []
    assert len(world.edges_of(["anna"], direction="in")) == 1
    assert len(world.edges_of(["importer", "anna"])) == 1
    with pytest.raises(NotFound, match="unknown node"):
        world.add_edge(Edge("importer", "OWNED_BY", "ghost", statement.id))


def test_neighbors_walks_edges_and_hierarchy_but_not_through_the_root(world):
    statement = say(world, "importer", "Owner", "Anna")
    world.add_edge(Edge("importer", "OWNED_BY", "anna", statement.id))
    near = world.neighbors("importer", depth=1)
    assert [(n.id, hop) for n, hop in near.nodes] == [("importer", 0), ("backend", 1), ("anna", 1)]
    assert {(e.source, e.type, e.target) for e in near.edges} == {
        ("importer", HIERARCHY_EDGE, "backend"),
        ("importer", "OWNED_BY", "anna"),
    }
    far = world.neighbors("importer", depth=3)
    assert {n.id for n, _ in far.nodes} == {"importer", "backend", "anna", "northstar", "team", "frontend"}
    assert ROOT_ID not in {n.id for n, _ in far.nodes}
    assert far.truncated == {}


def test_neighbors_caps_fan_out_and_node_count(world):
    for index in range(30):
        world.create_node(Node(f"p{index}", f"Person {index}", "person", "team"))
    wide = world.neighbors("anna", depth=2, max_fanout=25)
    assert {n.id for n, _ in wide.nodes} == {"anna", "team"}  # team has 31 children: listed, not expanded
    assert wide.truncated == {"fan_out_cap": 1}
    capped = world.neighbors("team", depth=1, max_nodes=10)
    assert len(capped.nodes) == 10 and capped.truncated["node_cap"] == 23  # 31 children + parent - 9 kept


# --- documents -------------------------------------------------------------------


def put(store, key, text, *, node=None, title="Guide", sections=None):
    sections = sections or [("Intro", text)]
    vectors = fake_embed([body for _, body in sections])
    return store.put_document(Document(key, title, text, node=node, author="anna"), sections, vectors)


def test_documents_are_versioned_and_old_versions_stay(world):
    first = put(world, "docs/deploy.md", "Deploy with make deploy.", node="backend")
    assert (first.version, first.node, first.author) == (1, "backend", "anna")
    same = put(world, "docs/deploy.md", "Deploy with make deploy.", node="backend")
    assert same.version == 1
    second = put(world, "docs/deploy.md", "Deploy with the pipeline only.", node="backend")
    assert second.version == 2 and second.text == "Deploy with the pipeline only."
    old = world.get_document("docs/deploy.md", version=1)
    assert old.text == "Deploy with make deploy." and old.version == 1
    assert world.get_document("docs/deploy.md", version=7) is None
    assert world.get_document("missing") is None
    assert [s.text for s in world.sections_of("docs/deploy.md")] == ["Deploy with the pipeline only."]
    assert world.search_documents(query="make") == []


def test_document_metadata_can_change_without_a_new_version(world):
    put(world, "docs/a.md", "Body text.", node="backend", title="Old title")
    updated = put(world, "docs/a.md", "Body text.", node="frontend", title="New title")
    assert (updated.version, updated.title, updated.node) == (1, "New title", "frontend")
    assert [h.id for h in world.search_documents(query="new title")] == [world.sections_of("docs/a.md")[0].id]


def test_search_documents_by_text_and_vector_with_scope(world):
    put(world, "docs/backend.md", "Rollback procedure for the backend database.", node="backend")
    put(world, "docs/frontend.md", "Styling rules for the frontend.", node="frontend")
    put(world, "docs/general.md", "General rollback checklist.")
    backend, frontend, general = (world.sections_of(k)[0].id for k in ("docs/backend.md", "docs/frontend.md", "docs/general.md"))
    assert {h.id for h in world.search_documents(query="rollback")} == {backend, general}
    assert {h.id for h in world.search_documents(query="rollback", scope=["frontend"])} == {general}
    vector = fake_embed(["rollback procedure"])[0]
    assert [h.id for h in world.search_documents(vector=vector, limit=1)] == [backend]
    assert {h.id for h in world.search_documents(vector=vector, scope=["frontend"])} == {frontend, general}
    section = world.get_sections([general, 999, backend])
    assert [s.id for s in section] == [general, backend]
    assert (section[0].document, section[0].title, section[0].heading, section[0].node) == ("docs/general.md", "Guide", "Intro", None)
    with pytest.raises(StoreError, match="either a query or a vector"):
        world.search_documents()


def test_list_documents(world):
    put(world, "docs/backend.md", "x", node="backend")
    put(world, "docs/general.md", "y")
    assert {d.key for d in world.list_documents()} == {"docs/backend.md", "docs/general.md"}
    assert {d.key: d.node for d in world.list_documents()} == {"docs/backend.md": "backend", "docs/general.md": None}
    assert all(d.text == "" for d in world.list_documents())


def test_put_document_checks_vectors(world):
    with pytest.raises(StoreError, match="one vector per section"):
        world.put_document(Document("k", "T", "a b"), [("", "a"), ("", "b")], fake_embed(["a"]))


# --- conflicts ---------------------------------------------------------------------


def test_conflicts_open_list_and_resolve(world):
    a = say(world, "backend", "Database", "MySQL")
    b = say(world, "backend", "Database", "PostgreSQL")
    conflict = world.open_conflict("contradiction", [b.id, a.id], note="two databases")
    assert conflict.open and conflict.statements == (a.id, b.id) and conflict.kind == "contradiction"
    assert world.open_conflict("contradiction", [a.id, b.id]).id == conflict.id  # identical: not opened twice
    assert world.conflicts_of([a.id, b.id, 999]) == {a.id: conflict.id, b.id: conflict.id}
    assert [c.id for c in world.list_conflicts()] == [conflict.id]
    with pytest.raises(StoreError, match="not part of conflict"):
        world.resolve_conflict(conflict.id, 999)
    resolved = world.resolve_conflict(conflict.id, b.id)
    assert not resolved.open and resolved.winner == b.id and resolved.resolved_at
    assert world.list_conflicts() == [] and world.conflicts_of([a.id]) == {}
    assert [c.id for c in world.list_conflicts(open_only=False)] == [conflict.id]
    assert world.get_statement(a.id).active  # statuses are the caller's decision
    with pytest.raises(NotFound, match="unknown conflict"):
        world.resolve_conflict(77, None)
    with pytest.raises(StoreError, match="at least two"):
        world.open_conflict("contradiction", [a.id])


def test_conflicts_can_be_joined_and_listed_by_statement(world):
    a = say(world, "backend", "Database", "MySQL")
    b = say(world, "backend", "Database", "PostgreSQL")
    c = say(world, "backend", "Database", "SQLite")
    d = say(world, "frontend", "Framework", "React")
    first = world.open_conflict("contradiction", [a.id, b.id])
    joined = world.join_conflict(first.id, [c.id, a.id])
    assert joined.id == first.id and joined.statements == (a.id, b.id, c.id) and joined.open
    other = world.open_conflict("contradiction", [c.id, d.id], note="across two nodes")
    assert [x.id for x in world.list_conflicts(statements=[a.id])] == [first.id]
    assert [x.id for x in world.list_conflicts(statements=[c.id])] == [first.id, other.id]
    assert world.list_conflicts(statements=[]) == [] and world.list_conflicts(statements=[999]) == []
    world.resolve_conflict(first.id, a.id)
    assert [x.id for x in world.list_conflicts(statements=[c.id])] == [other.id]
    assert [x.id for x in world.list_conflicts(open_only=False, statements=[c.id])] == [first.id, other.id]
    with pytest.raises(StoreError, match="not open"):
        world.join_conflict(first.id, [d.id])
    with pytest.raises(StoreError, match="not open"):
        world.join_conflict(77, [d.id])


def databases(world, *names):
    return [say(world, "backend", "Database", name) for name in names]


def test_a_conflict_carries_what_the_checker_thinks_of_it_and_stays_open(world):
    a, b, c = databases(world, "MySQL", "PostgreSQL", "SQLite")
    conflict = world.open_conflict("contradiction", [a.id, b.id])
    assert conflict.assessment == ""  # nobody has looked yet
    assessed = world.assess_conflict(conflict.id, ASSESSMENT_COMPATIBLE)
    assert assessed.assessment == "likely compatible" and assessed.open and world.get_conflict(conflict.id) == assessed
    with pytest.raises(StoreError, match=r"unknown assessment 'maybe' \(one of: confirmed, likely duplicate, likely compatible\)"):
        world.assess_conflict(conflict.id, "maybe")
    with pytest.raises(NotFound, match="unknown conflict C77"):
        world.assess_conflict(77, ASSESSMENT_CONFIRMED)

    assert world.join_conflict(conflict.id, [a.id]).assessment == ASSESSMENT_COMPATIBLE  # nobody new: it stands
    assert world.join_conflict(conflict.id, [c.id]).assessment == ""  # it was said about two statements, not three
    assert world.assess_conflict(conflict.id, ASSESSMENT_CONFIRMED).assessment == "confirmed"
    assert world.assess_conflict(conflict.id, "").assessment == ""  # and it can be taken back
    world.assess_conflict(conflict.id, ASSESSMENT_DUPLICATE)
    world.resolve_conflict(conflict.id, a.id)
    late = world.assess_conflict(conflict.id, ASSESSMENT_CONFIRMED)  # decided while the checker was thinking
    assert not late.open and late.assessment == ASSESSMENT_DUPLICATE


def test_conflicts_are_listed_by_what_the_checker_thinks_of_them(world):
    statements = databases(world, "MySQL", "PostgreSQL", "SQLite", "Oracle", "DB2")
    compatible, unseen, confirmed, duplicate = (
        world.open_conflict("contradiction", [statements[0].id, other.id]).id for other in statements[1:]
    )
    world.assess_conflict(compatible, ASSESSMENT_COMPATIBLE)
    world.assess_conflict(confirmed, ASSESSMENT_CONFIRMED)
    world.assess_conflict(duplicate, ASSESSMENT_DUPLICATE)

    def listed(**how):
        return [conflict.id for conflict in world.list_conflicts(**how)]

    assert listed() == [compatible, unseen, confirmed, duplicate]  # as they were opened
    assert listed(by_assessment=True) == [confirmed, unseen, duplicate, compatible]  # what needs a person first
    assert listed(assessment=ASSESSMENT_CONFIRMED) == [confirmed] and listed(assessment="") == [unseen]
    assert listed(assessment=ASSESSMENT_DUPLICATE, statements=[statements[4].id]) == [duplicate]
    assert listed(assessment=ASSESSMENT_DUPLICATE, statements=[statements[1].id]) == []
    world.resolve_conflict(confirmed, statements[0].id)
    assert listed(by_assessment=True) == [unseen, duplicate, compatible]
    assert listed(by_assessment=True, open_only=False) == [confirmed, unseen, duplicate, compatible]


def test_a_conflict_ends_with_one_of_three_decisions_or_with_nothing_left_to_decide(world):
    a, b, c = databases(world, "MySQL", "PostgreSQL", "Postgres")

    def conflict(*members):
        return world.open_conflict("contradiction", [m.id for m in members]).id

    won = world.resolve_conflict(conflict(a, b), b.id, outcome=OUTCOME_WINNER, by="Fatih")
    assert (won.outcome, won.winner, won.decided_by, won.open) == ("winner", b.id, "Fatih", False)
    merged = world.resolve_conflict(conflict(b, c), b.id, outcome=OUTCOME_MERGED, by="agent")
    assert (merged.outcome, merged.winner, merged.decided_by) == ("merged", b.id, "agent")
    held = world.resolve_conflict(conflict(a, c), outcome=OUTCOME_ALL_HOLD, by="Fatih")
    assert (held.outcome, held.winner, held.decided_by) == ("all hold", None, "Fatih")
    moot = world.resolve_conflict(conflict(a, b, c), a.id, "settled by #9", outcome=OUTCOME_SETTLED)
    assert (moot.outcome, moot.winner, moot.decided_by, moot.note) == ("settled", a.id, "", "settled by #9")
    assert all(world.get_statement(s.id).active for s in (a, b, c))  # statuses are the caller's decision

    # Whoever does not say how it ended: a winner makes it a decision for that statement, nothing makes it unknown.
    d, e = databases(world, "Oracle", "DB2")
    assert world.resolve_conflict(conflict(d, e), e.id, "decided by somebody").outcome == "winner"
    assert world.resolve_conflict(conflict(a, e), None).outcome == ""

    open_one = conflict(b, d)
    for refused, message in (
        (lambda: world.resolve_conflict(open_one, d.id, outcome="draw"), r"unknown outcome 'draw' \(one of: winner, all hold, merged, settled\)"),
        (lambda: world.resolve_conflict(open_one, d.id, outcome=OUTCOME_ALL_HOLD), "names no winner"),
        (lambda: world.resolve_conflict(open_one, outcome=OUTCOME_WINNER), "needs the statement"),
        (lambda: world.resolve_conflict(open_one, outcome=OUTCOME_MERGED), "needs the statement"),
        (lambda: world.resolve_conflict(open_one, a.id, outcome=OUTCOME_WINNER), "not part of conflict"),
        (lambda: world.resolve_conflict(won.id, b.id, outcome=OUTCOME_WINNER), "is not open"),
    ):
        with pytest.raises(StoreError, match=message):
            refused()
    assert world.get_conflict(open_one).open and world.get_conflict(won.id).decided_by == "Fatih"


def test_statements_that_all_hold_are_remembered_as_compatible_pair_by_pair(world):
    """So that whoever is about to contest two statements can see that a person already said they go together."""
    a, b, c = databases(world, "MySQL", "PostgreSQL", "SQLite")
    world.record_pair(a.id, b.id, "incompatible", by="checker")  # why the conflict was opened
    conflict = world.open_conflict("contradiction", [a.id, b.id, c.id])
    world.resolve_conflict(conflict.id, outcome=OUTCOME_ALL_HOLD, by="Fatih")
    assert world.pair_verdicts(a.id) == {b.id: VERDICT_COMPATIBLE, c.id: VERDICT_COMPATIBLE}
    assert world.pair_verdicts(c.id) == {a.id: "compatible", b.id: "compatible"}
    assert [(p.a, p.b, p.by) for p in world.recorded_pairs(verdict=VERDICT_COMPATIBLE)] == [
        (a.id, b.id, "Fatih"),
        (a.id, c.id, "Fatih"),
        (b.id, c.id, "Fatih"),
    ]
    d, e = databases(world, "Oracle", "DB2")
    world.resolve_conflict(world.open_conflict("contradiction", [d.id, e.id]).id, e.id, outcome=OUTCOME_WINNER, by="Fatih")
    assert world.pair_verdicts(d.id) == {}  # a winner says nothing about pairs


# --- the capture queue ------------------------------------------------------------


def test_what_was_said_waits_in_the_capture_queue_until_it_has_become_statements(world):
    """With everything a later extraction needs: nothing of it lives in a running process only."""
    said = Capture(
        "From now on we deploy on Tuesdays.",
        author="Dana",
        session="s-17",
        focus="backend",
        said_at=1_800_000_000.0,
        routing={"CLAUDE_CODE_USE_VERTEX": "1"},
    )
    before = time.time()
    first = world.enqueue_capture(said)
    second = world.enqueue_capture(Capture("Never on Fridays."))
    assert first == Capture(said.text, "Dana", "s-17", "backend", 1_800_000_000.0, {"CLAUDE_CODE_USE_VERTEX": "1"}, id=first.id)
    assert first.id < second.id and before <= second.said_at <= time.time()
    assert (second.author, second.session, second.focus, second.routing) == ("", "", None, {})
    assert world.pending_captures() == [first, second] and world.pending_captures(limit=1) == [first]
    assert world.counts()["capture_queue"] == 2 and world.counts()["captures_parked"] == 0

    world.finish_capture(first.id)
    world.finish_capture(first.id)  # after a crash between writing and finishing it is finished twice
    assert world.pending_captures() == [second]
    third = world.enqueue_capture(Capture("And never before nine."))
    assert third.id > second.id  # a number names one capture for good


def test_a_capture_that_keeps_failing_is_parked_until_a_person_retries_or_drops_it(world):
    stuck = world.enqueue_capture(Capture("We use pnpm, never npm.", author="Dana"))
    behind = world.enqueue_capture(Capture("Tom owns the importer."))
    once = world.fail_capture(stuck.id, "the model did not return JSON", park_after=3)
    assert (once.attempts, once.last_error, once.parked) == (1, "the model did not return JSON", False)
    assert world.pending_captures() == [once, behind]
    world.fail_capture(stuck.id, "the model did not return JSON", park_after=3)
    parked = world.fail_capture(stuck.id, "still no JSON", park_after=3)
    assert (parked.attempts, parked.last_error, parked.parked) == (3, "still no JSON", True)
    assert world.pending_captures() == [behind] and world.parked_captures() == [parked]  # it no longer stands in the way
    assert world.counts()["capture_queue"] == 1 and world.counts()["captures_parked"] == 1
    assert world.journal(kind="capture_parked")[0]["capture"] == stuck.id

    again = world.retry_capture(stuck.id)
    assert (again.attempts, again.parked, again.last_error) == (0, False, "still no JSON")
    assert world.pending_captures() == [again, behind] and world.parked_captures() == []
    for _ in range(5):  # nobody says when to park: an outage is not the capture's fault
        waiting = world.fail_capture(stuck.id, "the model cannot be reached")
    assert (waiting.attempts, waiting.parked) == (5, False)

    dropped = world.drop_capture(stuck.id, by="Dana")
    assert dropped.text == "We use pnpm, never npm." and world.pending_captures() == [behind]
    entry = world.journal(kind="capture_dropped")[0]
    assert (entry["capture"], entry["by"], entry["author"], entry["characters"]) == (stuck.id, "Dana", "Dana", 23)
    assert "pnpm" not in str(world.journal(limit=100))  # who drops a capture wants its words gone, not moved
    for gone in (lambda: world.fail_capture(stuck.id, "x"), lambda: world.retry_capture(stuck.id), lambda: world.drop_capture(stuck.id)):
        with pytest.raises(NotFound, match=f"unknown capture {stuck.id}"):
            gone()


# --- checker bookkeeping, journal, meta ------------------------------------------


def test_check_queue_and_checked_pairs(world):
    world.enqueue_check(5)
    world.enqueue_check(3)
    world.enqueue_check(5)
    assert world.pending_checks() == [3, 5] and world.pending_checks(limit=1) == [3]
    world.finish_check(3)
    assert world.pending_checks() == [5]
    world.record_pair(5, 2, "duplicate")
    world.record_pair(7, 5, "independent")
    assert world.checked_pairs(5) == {2, 7} and world.checked_pairs(2) == {5} and world.checked_pairs(1) == set()


def test_a_pair_keeps_its_last_verdict_and_who_gave_it(world):
    """The pairs are the record of what was compared - for the checker, for a decision, and for whoever
    measures where conflicts come from. Unlike the journal they are never shortened."""
    before = time.time()
    world.record_pair(5, 2, "incompatible", by="checker")
    world.record_pair(7, 5, "independent")
    assert world.pair_verdicts(5) == {2: "incompatible", 7: "independent"} and world.pair_verdicts(2) == {5: "incompatible"}
    assert world.pair_verdicts(1) == {}
    world.record_pair(2, 5, VERDICT_COMPATIBLE, by="Fatih")  # the same pair, whichever way round: a person overrules
    assert world.pair_verdicts(5) == {2: "compatible", 7: "independent"} and world.checked_pairs(5) == {2, 7}
    pairs = world.recorded_pairs()
    assert [(p.a, p.b, p.verdict, p.by) for p in pairs] == [(2, 5, "compatible", "Fatih"), (5, 7, "independent", "")]
    assert all(before <= p.at <= time.time() for p in pairs)
    assert [(p.a, p.b) for p in world.recorded_pairs(verdict="independent")] == [(5, 7)]
    assert world.recorded_pairs(verdict="duplicate") == []
    for number in range(300):
        world.log("checked", {"new": number})
    assert len(world.recorded_pairs()) == 2


def test_a_check_that_keeps_failing_is_parked_and_stops_holding_up_the_queue(world):
    """The queue is worked off oldest first: one statement whose check always fails must not be the end of it."""
    for statement in (3, 5, 8):
        world.enqueue_check(statement)
    assert world.fail_check(3, "the model did not return JSON", park_after=3) == 1
    assert world.pending_checks() == [3, 5, 8] and world.parked_checks() == {}
    assert world.fail_check(3, "the model did not return JSON", park_after=3) == 2
    assert world.fail_check(3, "still no JSON", park_after=3) == 3
    assert world.pending_checks() == [5, 8] and world.parked_checks() == {3: "still no JSON"}
    assert world.counts()["check_queue"] == 2 and world.counts()["checks_parked"] == 1
    parked = world.journal(kind="check_parked")[0]
    assert (parked["statement"], parked["attempts"], parked["error"]) == (3, 3, "still no JSON")

    for _ in range(4):  # nobody says when to park: the model being away is not the statement's fault
        world.fail_check(5, "the model cannot be reached")
    assert world.pending_checks() == [5, 8]
    world.enqueue_check(5)  # it waits already: nothing changes, its failures stay counted
    assert world.fail_check(5, "the model cannot be reached") == 5
    world.enqueue_check(3)  # a parked one gets a fresh start
    assert world.pending_checks() == [3, 5, 8] and world.parked_checks() == {}
    assert world.fail_check(3, "no JSON", park_after=3) == 1
    world.finish_check(3)
    assert world.fail_check(3, "it is not queued any more") == 0 and world.pending_checks() == [5, 8]


def test_journal_and_meta(world):
    world.log("rejected", {"reason": "protected aspect", "aspect": "Budget"})
    world.log("placed", {"node": "importer"})
    entries = world.journal()
    assert [e["kind"] for e in entries] == ["placed", "rejected"]
    assert entries[1]["reason"] == "protected aspect" and entries[1]["at"] > 0
    assert [e["kind"] for e in world.journal(kind="rejected")] == ["rejected"]
    world.log("written", {"kind": "rule", "id": 4711, "at": "noon", "statement": 9})
    newest = world.journal(limit=1)[0]  # what makes the entry is not for its data to overwrite
    assert (newest["kind"], newest["statement"]) == ("written", 9) and newest["id"] > entries[0]["id"] and newest["at"] >= entries[0]["at"]
    assert world.get_meta("embedder") is None
    world.set_meta("embedder", "hash")
    world.set_meta("embedder", "minilm")
    assert world.get_meta("embedder") == "minilm"


# --- transactions and persistence -------------------------------------------------


def test_failed_transaction_leaves_no_trace(world):
    keep = say(world, "backend", "Database", "PostgreSQL", "PostgreSQL it is.")
    with pytest.raises(RuntimeError), world.transaction():
        world.create_node(Node("ghost", "Ghost", "component", "northstar"))
        world.move_node("importer", "frontend")
        say(world, "ghost", "Note", "x", "A haunted statement.")
        world.set_status(keep.id, STATUS_REJECTED)
        raise RuntimeError("boom")
    assert world.get_node("ghost") is None and world.lookup(["ghost"]) == {}
    assert world.get_node("importer").parent == "backend"
    assert world.search_text("haunted") == []
    assert [h.id for h in world.search_text("postgresql")] == [keep.id]
    assert [h.id for h in world.search_vector(fake_embed(["PostgreSQL it is."])[0])] == [keep.id]


def test_nested_transaction_failure_keeps_the_outer_work(world):
    with world.transaction():
        world.create_node(Node("kept", "Kept", "component", "northstar"))
        with pytest.raises(RuntimeError), world.transaction():
            world.create_node(Node("dropped", "Dropped", "component", "northstar"))
            raise RuntimeError("inner")
    assert world.get_node("kept") is not None and world.get_node("dropped") is None


def test_a_transaction_keeps_other_writers_out(world):
    """Read a slot, decide, write: the write path is only right if nobody writes in between."""
    contenders = 6
    together = threading.Barrier(contenders)
    failures: list[BaseException] = []

    def take_the_slot(name: str) -> None:
        try:
            together.wait(timeout=10)
            with world.transaction():
                if not world.statements_for(["backend"], aspect="Owner"):
                    time.sleep(0.005)  # long enough for every other thread to read the empty slot too
                    say(world, "backend", "Owner", name)
        except BaseException as error:
            failures.append(error)

    threads = [threading.Thread(target=take_the_slot, args=(f"person {number}",)) for number in range(contenders)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert failures == [] and len(world.statements_for(["backend"], aspect="Owner")) == 1


def test_everything_survives_a_reopen(tmp_path, open_store):
    path = tmp_path / "data" / "graph.db"
    first = open_store(path)
    first.create_node(Node("northstar", "Northstar", "project", ROOT_ID, aliases=("NSP",), scaffold=True))
    first.create_node(Node("backend", "Backend", "component", "northstar", unassigned=True))
    active = say(first, "backend", "Database", "PostgreSQL", "PostgreSQL it is.")
    gone = say(first, "backend", "Database", "MySQL", "MySQL it was.")
    first.set_status(gone.id, STATUS_SUPERSEDED, replaced_by=active.id, by="Dana", reason="we moved")
    put(first, "docs/a.md", "Some rollback text.", node="backend")
    first.set_meta("k", "v")
    waiting = first.enqueue_capture(Capture("Said just before the stop.", author="Dana", focus="backend", routing={"A": "b"}))
    parked = first.fail_capture(first.enqueue_capture(Capture("Never understood.")).id, "no JSON", park_after=1)
    first.close()

    second = open_store(path)
    assert second.pending_captures() == [waiting] and second.parked_captures() == [parked]
    assert [(c.statement, c.status, c.by, c.reason) for c in second.history()] == [(gone.id, STATUS_SUPERSEDED, "Dana", "we moved")]
    assert [n.id for n in second.ancestors("backend")] == ["northstar", ROOT_ID]
    assert second.get_node("backend").unassigned and second.get_node("northstar").aliases == ("NSP",)
    assert [h.id for h in second.search_text("postgresql")] == [active.id]
    assert second.search_text("mysql") == []
    assert [h.id for h in second.search_vector(fake_embed(["PostgreSQL it is."])[0])] == [active.id]
    assert len(second.search_documents(vector=fake_embed(["rollback"])[0])) == 1
    assert second.get_meta("k") == "v" and len(second.nodes()) == 3
    second.close()


def test_a_similarity_reads_the_same_before_and_after_a_reopen(tmp_path, open_store):
    """A store may keep vectors more coarsely than they come in - but then from the first moment on."""
    place = tmp_path / "data" / "graph.db"
    first = open_store(place)
    first.create_node(Node("backend", "Backend", "component", ROOT_ID))
    statement = say(first, "backend", "Note", "a", "tabs versus spaces debate")
    put(first, "docs/a.md", "Rollback procedure for the backend database.")
    query, about_documents = fake_embed(["spaces and tabs", "database rollback"])
    before = first.similarities(query, [statement.id])[statement.id]
    found_before = first.search_vector(query)[0].score
    section_before = first.search_documents(vector=about_documents)[0].score
    first.close()

    second = open_store(place)
    assert second.similarities(query, [statement.id])[statement.id] == before
    assert second.search_vector(query)[0].score == found_before
    assert second.search_documents(vector=about_documents)[0].score == section_before

    # The same for vectors that are filled in or replaced later.
    section = second.sections_of("docs/a.md")[0]
    second.replace_vectors({statement.id: fake_embed(["spaces"])[0]}, {section.id: fake_embed(["rollback"])[0]})
    replaced = second.similarities(query, [statement.id])[statement.id]
    section_replaced = second.search_documents(vector=about_documents)[0].score
    assert (replaced, section_replaced) != (before, section_before)
    second.close()
    third = open_store(place)
    assert third.similarities(query, [statement.id])[statement.id] == replaced
    assert third.search_documents(vector=about_documents)[0].score == section_replaced
    third.close()


# --- vectors that come later, or again ---------------------------------------------


def test_replace_vectors(world):
    a = say(world, "backend", "Note", "a", "alpha")
    untouched = say(world, "frontend", "Note", "b", "beta")
    section = put(world, "docs/a.md", "alpha doc")
    section_id = world.sections_of(section.key)[0].id
    new = fake_embed(["omega"])[0]
    world.replace_vectors({a.id: new, 4711: new}, {section_id: new, 4711: new})  # what is not there is passed over
    assert world.search_vector(new)[0].score == pytest.approx(1.0, abs=1e-3)
    assert world.search_documents(vector=new)[0].score == pytest.approx(1.0, abs=1e-3)
    assert np.isclose(world.similarities(fake_embed(["alpha"])[0], [a.id])[a.id], float(new @ fake_embed(["alpha"])[0]), atol=1e-3)
    assert [h.id for h in world.search_vector(new, scope=["frontend"])] == [untouched.id]  # each stays with its node
    assert world.search_vector(fake_embed(["beta"])[0])[0].id == untouched.id

    with pytest.raises(RuntimeError), world.transaction():
        world.replace_vectors({a.id: fake_embed(["beta"])[0]}, {section_id: fake_embed(["beta"])[0]})
        raise RuntimeError("boom")
    assert world.search_vector(new)[0].id == a.id and world.search_vector(new)[0].score == pytest.approx(1.0, abs=1e-3)
    assert world.search_documents(vector=new)[0].score == pytest.approx(1.0, abs=1e-3)


def test_missing_vectors_names_what_has_none_whatever_its_status(world):
    """Who lacks a vector can be asked without reading who has one - and a statement that is not
    active needs one too, for the day it returns."""
    with_vector = say(world, "backend", "Note", "a", "alpha")
    plain = world.add_statement(StatementDraft(node="backend", aspect="Note", value="b", text="beta"))
    merged = world.add_statement(StatementDraft(node="backend", aspect="Note", value="c", text="gamma", status="merged"))
    world.put_document(Document("docs/plain.md", "Guide", "delta doc"), [("Intro", "delta doc")])
    put(world, "docs/embedded.md", "epsilon doc")
    section = world.sections_of("docs/plain.md")[0]
    statements, sections = world.missing_vectors(10)
    assert [s.id for s in statements] == [plain.id, merged.id] and [s.id for s in sections] == [section.id]
    assert (statements[0].text, sections[0].title, sections[0].heading, sections[0].text) == ("beta", "Guide", "Intro", "delta doc")
    assert [[s.id for s in found] for found in world.missing_vectors(limit=1)] == [[plain.id], [section.id]]

    beta, gamma, delta = fake_embed(["beta", "gamma", "delta doc"])
    world.replace_vectors({plain.id: beta, merged.id: gamma}, {section.id: delta})
    assert world.missing_vectors(10) == ([], [])
    assert world.search_vector(beta)[0].id == plain.id and world.search_documents(vector=delta)[0].id == section.id
    assert merged.id not in {h.id for h in world.search_vector(gamma)}  # kept, but only active statements are searchable
    world.set_status(merged.id, STATUS_ACTIVE)
    assert world.search_vector(gamma)[0].id == merged.id
    assert world.search_vector(fake_embed(["alpha"])[0])[0].id == with_vector.id


def test_clear_vectors_drops_them_all_and_says_how_far_they_reached(world):
    """After a change of the embedding model no stored vector means anything - of whatever statement."""
    first = say(world, "backend", "Note", "a", "alpha")
    second = say(world, "backend", "Note", "b", "beta", status="rejected")
    late = world.add_statement(StatementDraft(node="backend", aspect="Note", value="c", text="gamma"))
    put(world, "docs/a.md", "delta doc")
    section = world.sections_of("docs/a.md")[0]
    alpha, beta, delta = fake_embed(["alpha", "beta", "delta doc"])
    with pytest.raises(RuntimeError), world.transaction():
        world.clear_vectors()
        raise RuntimeError("boom")
    assert world.search_vector(alpha)[0].id == first.id and world.missing_vectors(10)[0] == [late]  # it never happened

    assert world.clear_vectors() == second.id  # the newest statement that had one; ``late`` never did
    assert world.search_vector(alpha) == [] and world.search_documents(vector=delta) == []
    assert world.similarities(alpha, [first.id]) == {}
    statements, sections = world.missing_vectors(10)
    assert [s.id for s in statements] == [first.id, second.id, late.id] and [s.id for s in sections] == [section.id]
    world.set_status(second.id, STATUS_ACTIVE)
    assert world.search_vector(beta) == []  # the old vector did not come back with the statement
    assert [h.id for h in world.search_text("alpha")] == [first.id]  # full text is untouched
    assert world.clear_vectors() == 0  # nothing had one any more


def test_vectors_of_another_size_are_welcome_once_the_old_ones_are_gone(world):
    """Another model may have another dimension; what must never happen is two sizes side by side."""
    statement = say(world, "backend", "Note", "a", "alpha")
    put(world, "docs/a.md", "delta doc")
    section = world.sections_of("docs/a.md")[0]
    wide = np.zeros(768, dtype=np.float32)
    wide[5] = 1.0
    with pytest.raises(ValueError):  # a defect of the caller, not a refusal: see test_errors.py
        world.replace_vectors({statement.id: wide}, {})
    assert world.search_vector(fake_embed(["alpha"])[0])[0].id == statement.id  # and nothing was changed
    world.clear_vectors()
    world.replace_vectors({statement.id: wide}, {section.id: wide})
    assert world.search_vector(wide)[0].score == pytest.approx(1.0) and world.search_documents(vector=wide)[0].id == section.id
    other = world.add_statement(StatementDraft(node="backend", aspect="Note", value="b", text="beta"), wide)
    assert [h.id for h in world.search_vector(wide)] == [statement.id, other.id]
