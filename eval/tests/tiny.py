"""A hand-made world of a few statements, and a graph in exactly the state a test needs.

The world is small enough to count every measure by hand. The graph is not built
by the write path: each statement, replacement and conflict is put there through
the store's contract, so that a test says what the system "did" and the measures
are held to that - whatever the write path would decide today.
"""

from __future__ import annotations

from cgeval.catalog import LUMEN, PERSON, ROOT, TOOL, UNIT, WORK1, WORK2, WORK3
from cgeval.pipeline import Run, open_run
from cgeval.world import (
    Question,
    TruthNode,
    TruthStatement,
    WorkOrder,
    World,
    guide,
    ontology_yaml,
    scaffold_yaml,
)

from contextgraph.embedding import HashEmbedder
from contextgraph.llm import Llm
from contextgraph.model import Node, Statement, StatementDraft

PROJECT = "lumen-platform"


def _node(key: str, name: str, role: str, parent: str | None, identifier: str = "", orphan: bool = False) -> TruthNode:
    return TruthNode(key, name, role, LUMEN.types[role][0], parent, identifier, orphan)


NODES = [
    _node(PROJECT, "Lumen Platform", ROOT, None),
    _node("importer", "Importer", UNIT, PROJECT),
    _node("billing-api", "Billing API", UNIT, PROJECT),
    _node("csv-parser", "CSV Parser", UNIT, "importer"),
    _node("dana-whitfield", "Dana Whitfield", PERSON, PROJECT),
    _node("kafka", "Kafka", TOOL, PROJECT),
    _node("partner-onboarding", "Partner Onboarding", WORK1, PROJECT),
    _node("e-104", "E-104 Bulk upload", WORK2, "partner-onboarding", identifier="E-104"),
    _node("upload-progress-bar", "Upload progress bar", WORK3, None, orphan=True),
]

#: (node, aspect, value, role, the earlier statement it repeats, replaces or contradicts)
_SAID = [
    (PROJECT, "Indentation", "4 spaces", "base", None),  # 0
    ("importer", "Indentation", "tabs", "base", None),  # 1
    ("importer", "Test Framework", "pytest", "base", None),  # 2
    ("billing-api", "Purpose", "serves the public API", "base", None),  # 3
    ("billing-api", "Database", "PostgreSQL 16", "base", None),  # 4
    ("importer", "Formatter", "black", "base", None),  # 5
    ("importer", "Line Length", "100", "base", None),  # 6
    ("billing-api", "Linter", "ruff", "base", None),  # 7
    ("billing-api", "Forbidden Library", "requests", "base", None),  # 8
    (PROJECT, "Commit Format", "Conventional Commits", "base", None),  # 9
    ("csv-parser", "Runtime", "Python 3.13", "base", None),  # 10
    ("importer", "Owner", "Dana Whitfield", "base", None),  # 11
    ("e-104", "Priority", "high", "base", None),  # 12
    ("importer", "Indentation", "2 spaces", "supersede", 1),  # 13: replaced at once
    ("importer", "Test Framework", "unittest", "supersede", 2),  # 14: replaced through a statement in between
    ("billing-api", "Database", "MySQL 8", "supersede", 4),  # 15: stored elsewhere, the old value gave way to another
    ("billing-api", "Purpose", "builds monthly reports", "contradict", 3),  # 16: an open conflict
    ("importer", "Formatter", "ruff format", "contradict", 5),  # 17: applied as a replacement
    ("importer", "Line Length", "120", "contradict", 6),  # 18: a conflict the write path closed again
    (PROJECT, "Commit Format", "ticket id as prefix", "contradict", 9),  # 19: never stored
    (PROJECT, "Indentation", "4 spaces", "duplicate", 0),  # 20: merged
    ("e-104", "Priority", "high", "duplicate", 12),  # 21: stored in another spelling, a conflict
    ("importer", "Owner", "Dana Whitfield", "duplicate", 11),  # 22: recognized before it was written
    ("csv-parser", "Runtime", "Go 1.23", "contradict", 10),  # 23: a conflict a person decided
]
MULTI = {"Linter", "Forbidden Library"}


def world() -> World:
    statements = [
        TruthStatement(
            id=index,
            node=node,
            aspect=aspect,
            value=value,
            kind="fact" if aspect in ("Purpose", "Owner", "Priority", "Runtime") else "rule",
            activity="code",
            cardinality="multi" if aspect in MULTI else "single",
            role=role,
            ref=ref,
            revision=role == "supersede",
            author="Dana",
        )
        for index, (node, aspect, value, role, ref) in enumerate(_SAID)
    ]
    questions = [
        Question(0, 3, "What is the Billing API for?"),
        Question(1, 12, "How urgent is E-104?"),
        Question(2, 19, "How do we write commit messages?"),  # its statement was never stored
    ]
    orders = [
        WorkOrder(0, "importer", "code", True, expected=[[13], [17, 5], [19]], text="Add retry handling."),
        WorkOrder(1, "billing-api", "code", False, expected=[[7]], text="Refactor the Billing API handlers."),
    ]
    return World(
        name="tiny",
        theme=LUMEN.key,
        seed=0,
        scaffold_yaml=scaffold_yaml(LUMEN),
        ontology_yaml=ontology_yaml(LUMEN),
        guide=guide(LUMEN),
        nodes={node.key: node for node in NODES},
        statements=statements,
        questions=questions,
        work_orders=orders,
    )


class Hand:
    """Writes into the graph of a run by hand."""

    def __init__(self, run: Run):
        self.run = run
        self.store = run.graph.store

    def node(self, key: str, parent: str, *, unassigned: bool = False, name: str = "", type_: str = "") -> None:
        truth = self.run.world.nodes.get(key)
        self.store.create_node(
            Node(id=key, name=name or truth.name, type=type_ or truth.type, parent=parent, unassigned=unassigned)
        )

    def statement(self, node: str, aspect: str, value: str, *, said_with: int | None = None, free: bool = False) -> Statement:
        """Store a statement; ``said_with`` is the truth statement whose utterance produced it."""
        draft = StatementDraft(
            node=node,
            aspect=aspect,
            value=value,
            text=f"{node}: {aspect} is {value}.",
            kind="rule",
            activity="code",
            cardinality="multi" if aspect in MULTI or free else "single",
            free_aspect=free,
        )
        stored = self.store.add_statement(draft)
        if said_with is not None:
            self.run.produced.setdefault(said_with, []).append(stored.id)
        return stored

    def as_said(self, truth_id: int, **changes) -> Statement:
        """Store a truth statement the way the truth has it, or with what the system got wrong."""
        truth = self.run.world.statement(truth_id)
        fields = {"node": truth.node, "aspect": truth.aspect, "value": truth.value} | changes
        return self.statement(fields["node"], fields["aspect"], fields["value"], said_with=truth_id, free=changes.get("free", False))

    def replace(self, old: Statement, new: Statement, status: str = "superseded") -> None:
        self.store.set_status(old.id, status, replaced_by=new.id)

    def conflict(self, *statements: Statement, kind: str = "contradiction") -> int:
        return self.store.open_conflict(kind, [statement.id for statement in statements], "two values without an explicit change").id


def open_tiny(home, *, llm: Llm | None = None) -> Run:
    """The graph of the tiny world, empty but for its scaffold. Close the run when done."""
    return open_run(world(), home, llm=llm or Llm(runner=_no_model), embedder=HashEmbedder())


def _no_model(command, prompt, environment, timeout):
    raise AssertionError("this test must not ask a model")


def by_hand(run: Run) -> dict[str, Statement]:
    """Put the graph into the state the comments in ``_SAID`` describe.

    Returns the statements by a short name: ``s<truth id>`` for the one that stands for a
    truth statement, other names for what the system stored on the side.
    """
    hand = Hand(run)
    # Nodes: the CSV Parser hangs in the wrong place, Kafka was never created, and one
    # component exists that the truth does not know.
    hand.node("importer", "components")
    hand.node("billing-api", "components")
    hand.node("csv-parser", "components")
    hand.node("dana-whitfield", "team")
    hand.node("partner-onboarding", "work")
    hand.node("e-104", "partner-onboarding")
    hand.node("upload-progress-bar", "work", unassigned=True)
    hand.node("public-api", "components", name="Public API", type_="component")

    s: dict[str, Statement] = {}
    for truth_id in (0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12):
        s[f"s{truth_id}"] = hand.as_said(truth_id)
    # 8 landed on the aspect of 7: the two share a slot in the graph, not in truth.
    s["s8"] = hand.as_said(8, aspect="Linter")

    s["s13"] = hand.as_said(13)
    hand.replace(s["s1"], s["s13"])

    s["between"] = hand.statement("importer", "Test Framework", "nose2", said_with=5)
    hand.replace(s["s2"], s["between"])
    s["s14"] = hand.as_said(14)
    hand.replace(s["between"], s["s14"])

    s["other"] = hand.statement("billing-api", "Database", "SQLite", said_with=3)
    hand.replace(s["s4"], s["other"])
    s["s15"] = hand.as_said(15, aspect="Storage", free=True)

    s["s16"] = hand.as_said(16)
    hand.conflict(s["s3"], s["s16"])

    s["s17"] = hand.as_said(17)
    hand.replace(s["s5"], s["s17"])

    s["s18"] = hand.as_said(18)
    closed = hand.conflict(s["s6"], s["s18"])
    s["third"] = hand.statement("importer", "Line Length", "88", said_with=10)
    hand.replace(s["s6"], s["third"])
    hand.replace(s["s18"], s["third"])
    hand.store.resolve_conflict(closed, None, f"settled by #{s['third'].id}")

    s["s20"] = hand.as_said(20)
    hand.store.set_status(s["s20"].id, "merged", replaced_by=s["s0"].id)

    s["s21"] = hand.as_said(21, value="hoch")
    hand.conflict(s["s12"], s["s21"])

    s["s23"] = hand.as_said(23)
    decided = hand.conflict(s["s10"], s["s23"])
    hand.replace(s["s10"], s["s23"], status="rejected")
    hand.store.resolve_conflict(decided, s["s23"].id, "decided by dana")

    # Two statements nobody planted, in a conflict nobody planted.
    s["stray1"] = hand.statement("billing-api", "Runtime", "Python 3.12", said_with=7)
    s["stray2"] = hand.statement("billing-api", "Runtime", "Go 1.23", said_with=8)
    hand.conflict(s["stray1"], s["stray2"])
    return {name: hand.store.get_statement(statement.id) for name, statement in s.items()}
