"""The background checker: finds what the deterministic slot check cannot see.

It only looks at new statements, so its cost grows with what is written, not
with the size of the graph. For each new statement the candidates are

* the other active statements on the same slot, and
* up to five semantically similar statements (cosine >= 0.75) - except the same
  aspect on an ancestor or descendant, which is a specialization by design.

A model classifies each pair. Two things stay out of its hands:

* Whether an incompatibility is a supersession or a contradiction is decided by
  the ``revision`` flag of the new statement alone.
* What then happens (supersede, reject, open a conflict) follows the same
  rules as the slot check, including human-beats-agent.

Aspects are never merged here, and never on vector similarity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .constants import (
    CHECK_MIN_SIMILARITY,
    CHECK_NEIGHBORS,
    CONFLICT_CONTRADICTION,
    CONFLICT_SUPERSESSION,
    STATUS_MERGED,
    STATUS_REJECTED,
    STATUS_SUPERSEDED,
)
from .embedding import EmbeddingUnavailable
from .graph import Graph
from .llm import Llm, LlmError, Route
from .model import Statement
from .slots import decide, relate
from .text import as_text

MAX_SAME_SLOT = 8
#: Values side by side on a multi-valued slot are compared only if they read alike.
SAME_SLOT_MIN_SIMILARITY = 0.5

SYSTEM = """\
You check a knowledge graph for duplicates and contradictions. You receive one NEW statement and numbered OLDER
statements. Classify the relation of each older statement to the new one:

- "duplicate": both say the same thing for the same scope (different wording does not matter).
- "supersedes": same scope and topic, incompatible content, AND the new statement explicitly signals a change
  ("from now on", "we switch to", "no longer", "instead").
- "contradiction": same scope and topic, incompatible content, WITHOUT an explicit change signal (this includes
  forbidding versus allowing the same thing).
- "specialization": same topic, but one scope is nested inside the other, or one statement only refines the other
  with more detail. Both coexist.
- "independent": different topic, unrelated scopes, or compatible values that coexist (two different forbidden
  libraries, two different owners of two different things).

Pay close attention to scope: identically named things under different parents are distinct, and statements about
two different things never contradict each other.

Respond ONLY with JSON: [{"nr": 1, "relation": "..."}, ...] with exactly one entry per older statement."""

_RELATIONS = {
    "duplicate": "duplicate",
    "supersedes": "incompatible",
    "supersession": "incompatible",
    "replacement": "incompatible",
    "contradiction": "incompatible",
    "conflict": "incompatible",
    "specialization": "specialization",
    "independent": "independent",
    "unrelated": "independent",
}


@dataclass(slots=True)
class CheckReport:
    checked: int = 0
    llm_calls: int = 0
    merged: int = 0
    superseded: int = 0
    rejected: int = 0
    conflicts: int = 0
    errors: list[str] = field(default_factory=list)

    def __iadd__(self, other: CheckReport) -> CheckReport:
        for name in ("checked", "llm_calls", "merged", "superseded", "rejected", "conflicts"):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        self.errors += other.errors
        return self


class Checker:
    def __init__(self, graph: Graph, llm: Llm):
        self.graph = graph
        self.store = graph.store
        self.llm = llm

    def run(self, route: Route, *, limit: int = 20) -> CheckReport:
        """Work through the check queue, oldest statement first."""
        report = CheckReport()
        for statement_id in self.store.pending_checks(limit):
            try:
                report += self.check(statement_id, route)
            except LlmError as error:
                report.errors.append(f"#{statement_id}: {error}")
                break  # the model is unavailable; keep the queue and try again later
        return report

    def check(self, statement_id: int, route: Route) -> CheckReport:
        report = CheckReport(checked=1)
        new = self.store.get_statement(statement_id)
        if new is None or not new.active:
            self.store.finish_check(statement_id)
            return report
        candidates = self.candidates(new)
        if candidates:
            report.llm_calls = 1
            verdicts = self.judge(new, candidates, route)
            with self.store.transaction():
                for old, verdict in zip(candidates, verdicts, strict=True):
                    self.store.record_pair(new.id, old.id, verdict)
                    current = self.store.get_statement(new.id)
                    if current is not None and current.active:
                        self._apply(current, old, verdict, report)
        self.store.finish_check(statement_id)
        return report

    # --- candidates ------------------------------------------------------------

    def candidates(self, new: Statement) -> list[Statement]:
        """Older active statements worth a second look, same slot first."""
        done = self.store.checked_pairs(new.id)
        in_conflict = self._conflict_partners(new.id)
        value_type = self._value_type(new)

        def open_question(old: Statement) -> bool:
            return old.id != new.id and old.id < new.id and old.id not in done and old.id not in in_conflict

        on_slot = [
            old for old in self.store.statements_for([new.node], aspect=new.aspect, view=new.view) if open_question(old)
        ]
        scores = self._scores(new, [old.id for old in on_slot])
        same_slot = [old for old in on_slot if self._undecided(new, old, value_type, scores.get(old.id, 0.0))]
        same_slot = sorted(same_slot, key=lambda s: (-scores.get(s.id, 0.0), s.id))[:MAX_SAME_SLOT]
        similar = self._similar(new, {s.id for s in on_slot}, open_question)
        return [*same_slot, *similar]

    def _undecided(self, new: Statement, old: Statement, value_type: str, similarity: float) -> bool:
        """Same-slot pairs the slot check left open: unclear values, and values that stand
        side by side but read alike (a paraphrased duplicate, or a hidden contradiction)."""
        relation = relate(new, old, self.graph.ontology, value_type)
        if relation == "unclear":
            return True
        side_by_side = relation == "none" and new.modality == old.modality == "valid"
        return side_by_side and similarity >= SAME_SLOT_MIN_SIMILARITY

    def _similar(self, new: Statement, skip: set[int], open_question) -> list[Statement]:
        vector = self._vector(new)
        if vector is None:
            return []
        family = {new.node, *(n.id for n in self.store.ancestors(new.node)), *(n.id for n in self.store.descendants(new.node))}
        hits = [h for h in self.store.search_vector(vector, limit=CHECK_NEIGHBORS * 4 + 1) if h.score >= CHECK_MIN_SIMILARITY]
        found: list[Statement] = []
        for old in self.store.get_statements([h.id for h in hits]):
            if old.id in skip or not open_question(old):
                continue
            same_aspect = (old.aspect.lower(), old.view.lower()) == (new.aspect.lower(), new.view.lower())
            if same_aspect and old.node in family:
                continue  # same slot, or a specialization along the hierarchy
            found.append(old)
            if len(found) == CHECK_NEIGHBORS:
                break
        return found

    def _vector(self, statement: Statement):
        if self.graph.embedder is None:
            return None
        try:
            return self.graph.embedder.embed_one(statement.text)
        except EmbeddingUnavailable:
            return None

    def _scores(self, new: Statement, ids: list[int]) -> dict[int, float]:
        vector = self._vector(new)
        return {} if vector is None else self.store.similarities(vector, ids)

    def _conflict_partners(self, statement_id: int) -> set[int]:
        conflict_id = self.store.conflicts_of([statement_id]).get(statement_id)
        conflict = self.store.get_conflict(conflict_id) if conflict_id else None
        return set(conflict.statements) if conflict else set()

    def _value_type(self, statement: Statement) -> str:
        definition = self.graph.ontology.aspect(statement.aspect)
        return definition.value_type if definition else "text"

    # --- judging ---------------------------------------------------------------

    def describe(self, statement: Statement) -> str:
        negated = " (negated)" if statement.polarity == "-" else ""
        return (
            f"[Scope: {self.graph.path(statement.node)} | Aspect: {statement.label} | "
            f"Value: {statement.value}{negated} | by {statement.source}] {statement.text}"
        )

    def judge(self, new: Statement, olds: list[Statement], route: Route) -> list[str]:
        """One model call for all candidates of a statement. Returns one verdict per candidate."""
        prompt = (
            "NEW STATEMENT:\n"
            + self.describe(new)
            + "\n\nOLDER STATEMENTS:\n"
            + "\n".join(f"{number}. {self.describe(old)}" for number, old in enumerate(olds, 1))
        )
        answer = self.llm.ask_json(prompt, system=SYSTEM, model=route.check_model, environment=route.environment)
        verdicts = ["independent"] * len(olds)
        for item in answer if isinstance(answer, list) else []:
            if not isinstance(item, dict):
                continue
            try:
                number = int(item.get("nr"))
            except (TypeError, ValueError):
                continue
            if 1 <= number <= len(olds):
                verdicts[number - 1] = _RELATIONS.get(as_text(item.get("relation")).lower(), "independent")
        return verdicts

    # --- applying --------------------------------------------------------------

    def _apply(self, new: Statement, old: Statement, verdict: str, report: CheckReport) -> None:
        if not old.active or verdict in ("independent", "specialization"):
            return
        same_node = new.node == old.node
        if verdict == "duplicate":
            if not same_node:
                return  # the same rule in two places is not redundant
            decision = decide(new, old, "duplicate", new.created_at)
            if decision.action == "merge_old":
                self.store.set_status(old.id, STATUS_MERGED, replaced_by=new.id)
            elif decision.action == "supersede_old":
                self.store.set_status(old.id, STATUS_SUPERSEDED, replaced_by=new.id)
            else:
                self.store.set_status(new.id, STATUS_MERGED, replaced_by=old.id)
            report.merged += 1
            self._log(new, old, "duplicate", decision.action)
            return
        # Incompatible. Supersession or contradiction? The revision flag decides, never the model.
        relation = "supersedes" if new.revision else "contradicts"
        decision = decide(new, old, relation, new.created_at)
        if not same_node and decision.action != "conflict":
            # Across nodes nothing is replaced on a model's word; a human decides.
            kind = CONFLICT_SUPERSESSION if new.revision else CONFLICT_CONTRADICTION
            self.store.open_conflict(kind, [old.id, new.id], "found by the checker across two nodes")
            report.conflicts += 1
        elif decision.action == "supersede_old":
            self.store.set_status(old.id, STATUS_SUPERSEDED, replaced_by=new.id)
            report.superseded += 1
        elif decision.action == "reject_new":
            self.store.set_status(new.id, STATUS_REJECTED, replaced_by=old.id)
            report.rejected += 1
        elif decision.action == "reject_old":
            self.store.set_status(old.id, STATUS_REJECTED, replaced_by=new.id)
            report.rejected += 1
        elif decision.action == "conflict":
            self.store.open_conflict(decision.conflict_kind or CONFLICT_CONTRADICTION, [old.id, new.id], decision.reason)
            report.conflicts += 1
        self._log(new, old, relation, decision.action)

    def _log(self, new: Statement, old: Statement, relation: str, action: str) -> None:
        self.store.log("checked", {"new": new.id, "old": old.id, "relation": relation, "action": action})
