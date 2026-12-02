"""The slot check: how a new statement relates to what already stands on its slot.

A slot is a node plus an aspect (plus the view, if any). The comparison is
deterministic; the model has no say here.

==========================================================  =================================
comparison (both statements ``valid``)                      result
==========================================================  =================================
same value or same lifecycle state, same polarity           duplicate: the new one is merged
one value is a subset of the other                          unclear: the checker decides
other value, ``single``, ``revision: true``                 supersession: the old one is superseded
other value, ``single``, ``revision: false``                contradiction: open conflict
other value, ``multi``                                      nothing, both stay
same value, opposite polarity                               supersession or contradiction by ``revision``
==========================================================  =================================

``single`` means one *valid* value per node. A proposal or an open point never
supersedes or contradicts a valid statement; it stands beside it, labelled.

A supersession is applied automatically only if no non-human source replaces a
human statement and the new statement is younger; otherwise a conflict is
opened. In a contradiction between a human and a non-human source the
non-human statement is rejected.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .config import Ontology
from .constants import (
    CONFLICT_CONTRADICTION,
    CONFLICT_SUPERSESSION,
    SOURCE_AGENT,
    SOURCE_EXTRACTION,
    SOURCE_HUMAN,
)
from .model import Statement, StatementDraft
from .text import compare_values

Relation = Literal["duplicate", "unclear", "supersedes", "contradicts", "none"]
Action = Literal["merge_new", "merge_old", "supersede_old", "reject_new", "reject_old", "conflict", "check", "none"]

_TRUST = {SOURCE_EXTRACTION: 0, SOURCE_AGENT: 1, SOURCE_HUMAN: 2}
_VALID = "valid"


@dataclass(frozen=True, slots=True)
class Decision:
    action: Action
    other: int
    conflict_kind: str | None = None
    reason: str = ""


def same_value(new: StatementDraft | Statement, old: Statement, ontology: Ontology, value_type: str) -> bool:
    """Equal by comparison key, or - for status values - by lifecycle state."""
    if new.value_key and old.value_key:
        if new.value_key == old.value_key:
            return True
    elif _as_written(new.value) == _as_written(old.value):
        # A key without a letter or digit says nothing: "✓" and "✗" are not equal because neither
        # has one. The same holds for keys that 1.0 left empty for text in non-Latin scripts.
        return True
    if value_type == "status":
        state = ontology.lifecycle_state(new.value)
        return state is not None and state == ontology.lifecycle_state(old.value)
    return False


def _as_written(value: str) -> str:
    return " ".join(value.casefold().split())


def relate(new: StatementDraft | Statement, old: Statement, ontology: Ontology, value_type: str = "text") -> Relation:
    """How ``new`` relates to an active statement ``old`` on the same slot."""
    equal = same_value(new, old, ontology, value_type)
    same_polarity = new.polarity == old.polarity
    if new.modality != _VALID or old.modality != _VALID:
        return "duplicate" if equal and same_polarity else "none"
    if equal:
        if same_polarity:
            return "duplicate"
        return "supersedes" if new.revision else "contradicts"
    if compare_values(new.value_key, old.value_key) == "unclear":
        return "unclear"
    if ontology.cardinality_of(new) == "single":
        return "supersedes" if new.revision else "contradicts"
    return "none"


def decide(new: StatementDraft | Statement, old: Statement, relation: Relation, new_time: float) -> Decision:
    """Turn a relation into what happens to the two statements."""
    new_human, old_human = new.source == SOURCE_HUMAN, old.source == SOURCE_HUMAN
    if relation == "duplicate":
        if new.modality == _VALID and old.modality != _VALID:
            return Decision("supersede_old", old.id, reason="a proposal or open point was settled")
        if new.modality == old.modality and _TRUST.get(new.source, 0) > _TRUST.get(old.source, 0):
            return Decision("merge_old", old.id, reason="confirmed by a more trusted source")
        return Decision("merge_new", old.id, reason="says the same as an existing statement")
    if relation == "unclear":
        return Decision("check", old.id, reason="one value contains the other")
    if relation == "supersedes":
        if old_human and not new_human:
            return Decision("conflict", old.id, CONFLICT_SUPERSESSION, "only a human may replace a human statement")
        if new_time <= old.created_at:
            return Decision("conflict", old.id, CONFLICT_SUPERSESSION, "the new statement is not younger")
        return Decision("supersede_old", old.id, reason="explicit change")
    if relation == "contradicts":
        if new_human != old_human:
            return Decision(
                "reject_old" if new_human else "reject_new", old.id, reason="a human statement outranks it"
            )
        return Decision("conflict", old.id, CONFLICT_CONTRADICTION, "two values without an explicit change")
    return Decision("none", old.id)
