"""The one write path for statements.

A proposal - from the extraction model, from an agent or from a loader - is
only a suggestion. Everything from here on is deterministic: recognize or
place the node, check the aspect, compare with what stands on the slot, apply
the result, create edges. Every write runs in one transaction.

A filter (for secrets, for example) would hook in at the top of ``write``.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, replace

from .config import Behavior, Ontology
from .config.ontology import AspectDef, split_view
from .constants import (
    ACTIVITY_GENERAL,
    ACTIVITY_NAMES,
    CONFLICT_CONTRADICTION,
    CONFLICT_SUPERSESSION,
    DEFAULT_KIND,
    DEFAULT_MODALITY,
    KINDS,
    META_VECTORS_INCOMPLETE,
    MODALITIES,
    ROOT_ID,
    SOURCE_HUMAN,
    SOURCES,
    STATUS_ACTIVE,
    STATUS_MERGED,
    STATUS_REJECTED,
    STATUS_SUPERSEDED,
)
from .embedding import Embedder, EmbeddingUnavailable
from .errors import Invalid, NotFound
from .model import Conflict, Edge, Node, Statement, StatementDraft
from .placement import NodeRef, Placer
from .slots import Decision, decide, relate
from .store import GraphStore
from .text import as_text, typed_value_key

_LIST_SPLIT = re.compile(r"\s*(?:,|;|/|&|\band\b|\bund\b)\s*", re.IGNORECASE)
_PROPOSED = re.compile(
    r"^\W*(proposal|proposed|suggestion|suggest|draft|idea|vorschlag|vorgeschlagen|idee|entwurf)\b", re.IGNORECASE
)
_OPEN = re.compile(
    r"\b(tbd|to be decided|not (yet )?decided|undecided|unresolved|open question|noch offen|"
    r"nicht entschieden|ungeklärt|ungeklaert|unklar)\b",
    re.IGNORECASE,
)
_TRUE = {"true", "yes", "1", "ja", "y"}
#: A view written in another notation than "Aspect (View)": "Naming [Files]", "Naming: Files",
#: "Naming - Files", "Naming [views: Files]".
_OTHER_VIEW_NOTATION = re.compile(
    r"^(?P<aspect>.+?)\s*(?:[\[{<]\s*(?P<bracketed>.+?)\s*[\]}>]|[:/–-]\s*(?P<separated>.+))$"
)
_VIEW_PREFIX = re.compile(r"^views?\s*:\s*", re.IGNORECASE)


def _slot_of(statement: Statement) -> tuple[str, str, str]:
    return statement.node, statement.aspect.lower(), statement.view.lower()


class ProposalError(Invalid):
    """A proposal that cannot become a statement at all."""


def modality_from_text(value: str, text: str) -> str:
    """Fallback when a proposal carries no usable modality."""
    if _PROPOSED.search(value) or _PROPOSED.search(text):
        return "proposed"
    if _OPEN.search(value) or _OPEN.search(text):
        return "open"
    return DEFAULT_MODALITY


@dataclass(frozen=True, slots=True)
class Proposal:
    """A suggested statement, not yet validated."""

    aspect: str
    value: str
    text: str
    node: tuple[str, ...] = ()
    type: str | None = None
    parent: str | None = None
    kind: str = DEFAULT_KIND
    modality: str = DEFAULT_MODALITY
    activity: str = ACTIVITY_GENERAL
    polarity: str = "+"
    revision: bool = False

    @classmethod
    def from_raw(cls, raw: object) -> Proposal:
        """Build a proposal from loosely typed JSON. Models return lists, numbers or null
        where text was asked for; everything is coerced, nothing is trusted."""
        if not isinstance(raw, dict):
            raise ProposalError("a statement must be a JSON object")
        aspect, value = as_text(raw.get("aspect")), as_text(raw.get("value"))
        if not aspect:
            raise ProposalError("missing aspect")
        if not value:
            raise ProposalError("missing value")
        text = as_text(raw.get("text")) or f"{aspect}: {value}"
        node = raw.get("node")
        if isinstance(node, (list, tuple)):
            path = tuple(part for part in (as_text(p) for p in node) if part)
        else:
            path = tuple(part for part in [as_text(node)] if part)
        kind = as_text(raw.get("kind")).lower()
        modality = as_text(raw.get("modality")).lower()
        activity = as_text(raw.get("activity")).lower()
        revision = raw.get("revision")
        return cls(
            aspect=aspect,
            value=value,
            text=text,
            node=path,
            type=as_text(raw.get("type")).lower() or None,
            parent=as_text(raw.get("parent")) or None,
            kind=kind if kind in KINDS else DEFAULT_KIND,
            modality=modality if modality in MODALITIES else modality_from_text(value, text),
            activity=activity if activity in ACTIVITY_NAMES else ACTIVITY_GENERAL,
            polarity="-" if as_text(raw.get("polarity")) == "-" else "+",
            revision=revision if isinstance(revision, bool) else as_text(revision).lower() in _TRUE,
        )


@dataclass(slots=True)
class WriteResult:
    """What became of a proposal.

    ``outcome`` is one of: ``stored`` (active, nothing to report), ``merged``
    (a duplicate), ``superseded`` (active, replaced older statements),
    ``conflict`` (active, needs a human decision), ``rejected`` (stored as
    rejected because a human statement outranks it), ``refused`` (not written).
    """

    outcome: str
    statement: Statement | None = None
    node: Node | None = None
    created_nodes: list[Node] = field(default_factory=list)
    superseded: list[int] = field(default_factory=list)
    merged_into: int | None = None
    conflicts: list[Conflict] = field(default_factory=list)
    reason: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def written(self) -> bool:
        return self.statement is not None

    def summary(self) -> str:
        if self.statement is None:
            return f"not written: {self.reason}"
        where = f"'{self.node.name}'" if self.node else self.statement.node
        head = f"#{self.statement.id} [{self.statement.label}] on {where}"
        if self.outcome == "merged":
            text = f"{head}: already known as #{self.merged_into}, merged"
        elif self.outcome == "superseded":
            text = f"{head}: stored, replaces {', '.join(f'#{i}' for i in self.superseded)}"
        elif self.outcome == "conflict":
            text = f"{head}: stored, but conflicts with existing statements ({', '.join(f'C{c.id}' for c in self.conflicts)}) - a human has to decide"
        elif self.outcome == "rejected":
            text = f"{head}: rejected - {self.reason}"
        else:
            text = f"{head}: stored"
        return "; ".join([text, *self.notes])

    def to_dict(self) -> dict:
        return {
            "outcome": self.outcome,
            "statement": self.statement.id if self.statement else None,
            "node": self.node.id if self.node else None,
            "created_nodes": [n.id for n in self.created_nodes],
            "superseded": self.superseded,
            "merged_into": self.merged_into,
            "conflicts": [c.id for c in self.conflicts],
            "reason": self.reason,
            "notes": self.notes,
            "summary": self.summary(),
        }


@dataclass(frozen=True, slots=True)
class _Slot:
    aspect: str
    view: str
    cardinality: str
    value_type: str
    free: bool
    definition: AspectDef | None


class _Refused(Invalid):
    """Internal: the proposal is not written; the message says why."""


class Writer:
    def __init__(self, store: GraphStore, ontology: Ontology, behavior: Behavior, embedder: Embedder | None):
        self.store = store
        self.ontology = ontology
        self.behavior = behavior
        self.embedder = embedder
        self.placer = Placer(store, ontology)

    # --- writing ---------------------------------------------------------------

    def write(
        self,
        proposal: Proposal,
        *,
        source: str,
        author: str = "",
        session: str = "",
        focus: str = ROOT_ID,
        created_at: float | None = None,
        document: str = "",
    ) -> WriteResult:
        if source not in SOURCES:
            raise Invalid(f"unknown source '{source}'")
        try:
            with self.store.transaction():
                return self._write(proposal, source, author, session, focus, created_at, document)
        except _Refused as refusal:
            self.store.log(
                "refused",
                {"reason": str(refusal), "source": source, "node": list(proposal.node), "aspect": proposal.aspect, "value": proposal.value[:200]},
            )
            return WriteResult(outcome="refused", reason=str(refusal))

    def _write(
        self,
        proposal: Proposal,
        source: str,
        author: str,
        session: str,
        focus: str,
        created_at: float | None,
        document: str,
    ) -> WriteResult:
        result = WriteResult(outcome="stored")
        # Everything that can refuse a proposal is checked before the first write.
        resolution = self.placer.resolve(NodeRef(proposal.node, proposal.type, proposal.parent), focus=focus)
        if resolution.type is None:
            raise _Refused(resolution.error or "the node could not be resolved")
        slot = self._slot(proposal.aspect, resolution.type, source)

        node = self.placer.commit(resolution)
        result.node = node
        result.notes += resolution.notes
        if resolution.created:
            result.created_nodes.append(node)
        targets = self._targets(slot, proposal.value, focus, result) if slot.value_type == "reference" else []
        value_key = (
            "|".join(sorted(t.id for t in targets)) if targets else typed_value_key(proposal.value, slot.value_type)
        )
        now = created_at if created_at is not None else time.time()
        draft = StatementDraft(
            node=node.id,
            aspect=slot.aspect,
            view=slot.view,
            value=proposal.value,
            value_key=value_key,
            text=proposal.text,
            kind=proposal.kind,
            modality=proposal.modality,
            activity=proposal.activity,
            polarity=proposal.polarity,
            revision=proposal.revision,
            cardinality=slot.cardinality,
            free_aspect=slot.free,
            source=source,
            author=author,
            session=session,
            document=document,
            created_at=now,
        )

        existing = self.store.statements_for([node.id], aspect=slot.aspect, view=slot.view)
        decisions = [decide(draft, old, relate(draft, old, self.ontology, slot.value_type), now) for old in existing]

        merged = next((d for d in decisions if d.action == "merge_new"), None)
        rejected = next((d for d in decisions if d.action == "reject_new"), None)
        if merged is not None:
            statement = self._store(draft, status=STATUS_MERGED, replaced_by=merged.other)
            result.outcome, result.merged_into, result.reason = "merged", merged.other, merged.reason
        elif rejected is not None:
            statement = self._store(draft, status=STATUS_REJECTED, replaced_by=rejected.other)
            result.outcome, result.reason = "rejected", f"contradicts #{rejected.other}: {rejected.reason}"
        else:
            statement = self._store(draft)
            self._apply(statement, decisions, result)
            if statement.modality == DEFAULT_MODALITY and slot.definition is not None and slot.definition.edge:
                for target in targets:
                    self.store.add_edge(Edge(node.id, slot.definition.edge, target.id, statement.id))
            self.store.enqueue_check(statement.id)
        result.statement = self.store.get_statement(statement.id)
        self.store.log(
            "written",
            {"statement": statement.id, "outcome": result.outcome, "node": node.id, "aspect": statement.label, "source": source, "reason": result.reason},
        )
        return result

    def _store(self, draft: StatementDraft, *, status: str = STATUS_ACTIVE, replaced_by: int | None = None) -> Statement:
        # The vector is of the sentence alone. Node and aspect are matched structurally and
        # lexically; putting them into the vector would make everything on a slot look alike.
        vector = None
        if self.embedder is not None:
            try:
                vector = self.embedder.embed([draft.text])[0]
            except EmbeddingUnavailable:
                # The statement stays findable by full text; the vector is filled in later.
                self.store.set_meta(META_VECTORS_INCOMPLETE, "1")
        return self.store.add_statement(replace(draft, status=status, replaced_by=replaced_by), vector)

    def _apply(self, statement: Statement, decisions: list[Decision], result: WriteResult) -> None:
        touched: list[int] = []
        contested: dict[str, list[Decision]] = {}
        for decision in decisions:
            if decision.action == "supersede_old":
                self.store.set_status(decision.other, STATUS_SUPERSEDED, replaced_by=statement.id)
                result.superseded.append(decision.other)
                touched.append(decision.other)
            elif decision.action == "merge_old":
                self.store.set_status(decision.other, STATUS_MERGED, replaced_by=statement.id)
                touched.append(decision.other)
            elif decision.action == "reject_old":
                self.store.set_status(decision.other, STATUS_REJECTED, replaced_by=statement.id)
                result.notes.append(f"#{decision.other} was rejected: {decision.reason}")
                touched.append(decision.other)
            elif decision.action == "conflict":
                contested.setdefault(decision.conflict_kind or CONFLICT_CONTRADICTION, []).append(decision)
        for kind, rivals in contested.items():
            members = [statement.id, *(rival.other for rival in rivals)]
            result.conflicts.append(self.contest(kind, members, rivals[0].reason))
        if result.conflicts:
            result.outcome = "conflict"
        elif result.superseded:
            result.outcome = "superseded"
        self._close_settled_conflicts(touched, statement.id)

    def contest(self, kind: str, statement_ids: list[int], reason: str = "") -> Conflict:
        """Open a conflict, or add to the one that is already open on the same slot.

        A single-valued slot holds one valid value. Everything that competes for it
        belongs to one conflict, so that a human decides once and not once per pair.
        Statements on different slots never share a conflict: there, winning against
        one says nothing about the others.
        """
        slots = {_slot_of(statement) for statement in self.store.get_statements(statement_ids)}
        if len(slots) == 1:
            for conflict in self.store.list_conflicts(statements=statement_ids):
                members = self.store.get_statements(conflict.statements)
                if conflict.kind == kind and {_slot_of(member) for member in members} == slots:
                    return self.store.join_conflict(conflict.id, statement_ids)
        return self.store.open_conflict(kind, statement_ids, reason)

    def _close_settled_conflicts(self, statement_ids: list[int], because: int) -> None:
        """A conflict with fewer than two active statements has nothing left to decide."""
        for conflict in self.store.list_conflicts(statements=statement_ids):
            active = [s.id for s in self.store.get_statements(conflict.statements) if s.active]
            if len(active) < 2:
                self.store.resolve_conflict(conflict.id, active[0] if active else None, f"settled by #{because}")

    # --- aspects ---------------------------------------------------------------

    def _slot(self, label: str, node_type: str, source: str) -> _Slot:
        name, view = split_view(" ".join(label.split()))
        definition = self.ontology.aspect(name)
        if definition is None and not view:
            definition, view = self._in_other_notation(name)
        if definition is None:
            if self.behavior.free_aspects == "reject":
                raise _Refused(f"unknown aspect '{name}' (free_aspects: reject)")
            return _Slot(aspect=name, view=view, cardinality="multi", value_type="text", free=True, definition=None)
        if view:
            allowed = definition.view(view)
            if allowed is None:
                listed = ", ".join(definition.views) or "none"
                raise _Refused(f"view '{view}' is not allowed for aspect '{definition.name}' (allowed: {listed})")
            view = allowed
        if not definition.applies(node_type):
            raise _Refused(
                f"aspect '{definition.name}' does not apply to type '{node_type}' "
                f"(applies to: {', '.join(definition.applies_to)})"
            )
        if definition.protected and source != SOURCE_HUMAN:
            raise _Refused(f"aspect '{definition.name}' is protected: only humans may write it")
        return _Slot(definition.name, view, definition.cardinality, definition.value_type, False, definition)

    def _in_other_notation(self, label: str) -> tuple[AspectDef | None, str]:
        """A declared aspect with a declared view is still that aspect and view when the
        view is written differently. Nothing is guessed: both have to be declared."""
        match = _OTHER_VIEW_NOTATION.match(label)
        if match is None:
            return None, ""
        definition = self.ontology.aspect(match["aspect"])
        view = _VIEW_PREFIX.sub("", match["bracketed"] or match["separated"])
        if definition is None or definition.view(view) is None:
            return None, ""
        return definition, view

    def _targets(self, slot: _Slot, value: str, focus: str, result: WriteResult) -> list[Node]:
        """Resolve the node(s) a reference value names; unknown ones are created if their type is clear."""
        definition = slot.definition
        if definition is None:
            return []
        cleaned = " ".join(re.sub(r"\([^)]*\)", " ", value).split())
        parts = [p for p in _LIST_SPLIT.split(cleaned) if p] if slot.cardinality == "multi" else [cleaned]
        if len(parts) > 1:
            # "Research and Development" may be one node rather than a list of two.
            whole = self.placer.exact(cleaned, focus=focus, types=definition.target)
            if whole is not None:
                return [whole]
        targets: list[Node] = []
        for part in parts:
            resolution = self.placer.resolve(NodeRef((part,)), focus=focus, types=definition.target)
            if resolution.type is None:
                result.notes.append(f"no edge for '{part}': {resolution.error}")
                continue
            target = self.placer.commit(resolution)
            if resolution.created:
                result.created_nodes.append(target)
            result.notes += resolution.notes
            if target.id not in {t.id for t in targets}:
                targets.append(target)
        return targets

    # --- human decisions -------------------------------------------------------

    def forget(self, statement_id: int, *, by: str = "") -> Statement:
        """Set a statement to ``rejected``. Only on a human's wish; nothing is deleted."""
        with self.store.transaction():
            statement = self.store.get_statement(statement_id)
            if statement is None:
                raise NotFound(f"unknown statement #{statement_id}")
            updated = self.store.set_status(statement_id, STATUS_REJECTED)
            self._close_settled_conflicts([statement_id], statement_id)
            self.store.log("forgotten", {"statement": statement_id, "by": by})
            return updated

    def resolve_conflict(self, conflict_id: int, winner: int, *, by: str = "") -> Conflict:
        """Apply a human decision: the winner stays, every other statement of the conflict goes."""
        with self.store.transaction():
            conflict = self.store.get_conflict(conflict_id)
            if conflict is None:
                raise NotFound(f"unknown conflict C{conflict_id}")
            if not conflict.open:
                raise Invalid(f"conflict C{conflict_id} is already resolved")
            if winner not in conflict.statements:
                listed = ", ".join(f"#{s}" for s in conflict.statements)
                raise Invalid(f"statement #{winner} is not part of conflict C{conflict_id} (choose from {listed})")
            statements = {s.id: s for s in self.store.get_statements(conflict.statements)}
            kept = statements[winner]
            if not kept.active:
                self.store.set_status(winner, STATUS_ACTIVE)
            losers = [loser for loser in statements.values() if loser.id != winner and loser.active]
            for loser in losers:
                replaced = conflict.kind == CONFLICT_SUPERSESSION and kept.created_at > loser.created_at
                self.store.set_status(loser.id, STATUS_SUPERSEDED if replaced else STATUS_REJECTED, replaced_by=winner)
            resolved = self.store.resolve_conflict(conflict_id, winner, f"decided by {by}" if by else "")
            self._close_settled_conflicts([loser.id for loser in losers], winner)  # what else the decision settles
            self.store.log("conflict_resolved", {"conflict": conflict_id, "winner": winner, "by": by})
            return resolved
