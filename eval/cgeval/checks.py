"""What must hold in a graph after a run - whatever was said to it.

The measures say how well a run went; these say whether the graph is in a state
the product promises. They hold for every run of the evaluation, in which no
person decides anything: there a statement gives way only to a statement on its
own slot, and a conflict stays open only while it has something to decide.
"""

from __future__ import annotations

from collections import Counter

from contextgraph.model import Statement
from contextgraph.store import GraphStore

_EXAMPLES = 10


def invariants(store: GraphStore) -> dict:
    """The checks, each with the number of violations and a few of them to look at."""
    statements = {statement.id: statement for statement in store.statements_for(None, active_only=False)}
    undecidable = [
        conflict
        for conflict in store.list_conflicts()
        if sum(member in statements and statements[member].active for member in conflict.statements) < 2
    ]
    # Merged into, superseded by or rejected for a statement about something else: an aspect
    # was taken for another, and what was said about the first is gone.
    replaced = ((s, statements.get(s.replaced_by)) for s in statements.values() if s.replaced_by is not None)
    astray = [(statement, heir) for statement, heir in replaced if heir is not None and heir.slot != statement.slot]
    return {
        "open_conflicts_with_fewer_than_two_active": {
            "count": len(undecidable),
            "examples": [f"C{conflict.id}" for conflict in undecidable[:_EXAMPLES]],
        },
        "replacements_across_slots": {
            "count": len(astray),
            "by_status": _tally(statement.status for statement, _ in astray),
            "by_what_differs": _tally(_difference(statement, heir) for statement, heir in astray),
            "examples": [
                f"#{s.id} [{s.node} | {s.label}] {s.status} -> #{heir.id} [{heir.node} | {heir.label}]"
                for s, heir in astray[:_EXAMPLES]
            ],
        },
    }


def _tally(names) -> dict[str, int]:
    return dict(sorted(Counter(names).items()))


def _difference(statement: Statement, heir: Statement) -> str:
    """The coarsest part of the slot in which a statement and what replaced it differ."""
    parts = zip(("node", "aspect", "view"), statement.slot, heir.slot, strict=True)
    return next(name for name, mine, theirs in parts if mine != theirs)


def violated(checks: dict) -> list[str]:
    """Names of the checks that do not hold."""
    return [name for name, check in checks.items() if check["count"]]
