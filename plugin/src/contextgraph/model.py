"""Domain objects. The store hands these out and takes them in, never rows or SQL."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Final

from .constants import (
    DEFAULT_KIND,
    DEFAULT_MODALITY,
    SOURCE_EXTRACTION,
    SOURCE_HUMAN,
    STATUS_ACTIVE,
)
from .text import name_key

#: What the checker may say about an open conflict. It never closes one; an empty assessment
#: means it has not looked yet.
ASSESSMENT_CONFIRMED: Final = "confirmed"
ASSESSMENT_DUPLICATE: Final = "likely duplicate"
ASSESSMENT_COMPATIBLE: Final = "likely compatible"
ASSESSMENTS: Final = (ASSESSMENT_CONFIRMED, ASSESSMENT_DUPLICATE, ASSESSMENT_COMPATIBLE)
#: The order in which conflicts ask for a person: what the checker confirmed, what it has not
#: looked at, and last what it takes for the same thing said twice or for no contradiction at all.
ASSESSMENT_ORDER: Final = (ASSESSMENT_CONFIRMED, "", ASSESSMENT_DUPLICATE, ASSESSMENT_COMPATIBLE)

#: How a conflict ends. Three are decisions: one statement holds, all of them hold, or they are
#: merged because they say the same. ``settled`` is none: nothing was left to decide.
OUTCOME_WINNER: Final = "winner"
OUTCOME_ALL_HOLD: Final = "all hold"
OUTCOME_MERGED: Final = "merged"
OUTCOME_SETTLED: Final = "settled"
OUTCOMES: Final = (OUTCOME_WINNER, OUTCOME_ALL_HOLD, OUTCOME_MERGED, OUTCOME_SETTLED)

#: The verdict on two statements that were declared to hold side by side. The checker's own
#: verdicts are its vocabulary; this one is given when a conflict ends with ``all hold``.
VERDICT_COMPATIBLE: Final = "compatible"

#: Stands between the node ids in the comparison key of a reference value (``reference_key``).
REFERENCE_KEY_SEPARATOR: Final = "|"


@dataclass(frozen=True, slots=True)
class Node:
    """A thing statements are about. ``id`` is the stable key, ``name`` may change."""

    id: str
    name: str
    type: str
    parent: str | None
    aliases: tuple[str, ...] = ()
    description: str = ""
    scaffold: bool = False
    unassigned: bool = False
    created_at: float = 0.0

    def with_changes(self, **changes) -> Node:
        return replace(self, **changes)


def aspect_label(aspect: str, view: str = "") -> str:
    """``Status`` + ``Jira`` -> ``Status (Jira)``."""
    return f"{aspect} ({view})" if view else aspect


def reference_key(node_ids: Iterable[str]) -> str:
    """The comparison key of a value that names nodes: their ids, in whatever order they were named.

    The write path builds the key of a reference value like this, and the store rewrites
    it when one of the nodes is merged into another - two places that have to agree.
    """
    return REFERENCE_KEY_SEPARATOR.join(sorted(set(node_ids)))


@dataclass(frozen=True, slots=True)
class StatementDraft:
    """A statement as it enters the store. Everything is already validated."""

    node: str
    aspect: str
    value: str
    text: str
    view: str = ""
    kind: str = DEFAULT_KIND
    modality: str = DEFAULT_MODALITY
    activity: str = "general"
    polarity: str = "+"
    revision: bool = False
    cardinality: str = "multi"
    value_key: str = ""
    free_aspect: bool = False
    source: str = SOURCE_EXTRACTION
    author: str = ""
    session: str = ""
    document: str = ""
    created_at: float | None = None
    status: str = STATUS_ACTIVE
    replaced_by: int | None = None

    @property
    def label(self) -> str:
        return aspect_label(self.aspect, self.view)


@dataclass(frozen=True, slots=True)
class Statement:
    """A stored statement. Only ``status`` and ``replaced_by`` ever change."""

    id: int
    node: str
    aspect: str
    view: str
    value: str
    value_key: str
    text: str
    kind: str
    modality: str
    activity: str
    polarity: str
    revision: bool
    cardinality: str
    free_aspect: bool
    status: str
    replaced_by: int | None
    source: str
    author: str
    session: str
    document: str
    created_at: float

    @property
    def label(self) -> str:
        return aspect_label(self.aspect, self.view)

    @property
    def label_key(self) -> tuple[str, str]:
        """Aspect and view the way the store compares them: ``Test-Framework`` is ``Test Framework``."""
        return name_key(self.aspect), name_key(self.view)

    @property
    def slot(self) -> tuple[str, str, str]:
        """What holds one value if the aspect is single-valued: a node, an aspect and a view.

        The one definition of a slot. Whoever asks whether two statements stand on the
        same slot compares this, never the spelling.
        """
        return (self.node, *self.label_key)

    @property
    def active(self) -> bool:
        return self.status == STATUS_ACTIVE

    @property
    def human(self) -> bool:
        return self.source == SOURCE_HUMAN


@dataclass(frozen=True, slots=True)
class StatusChange:
    """One entry in the history of a statement: its status changed - when, by whom, why.

    A statement that was written in another status than ``active`` (a duplicate is
    stored as ``merged``) has one entry for that, with an empty ``old_status``.
    """

    id: int
    statement: int
    at: float
    old_status: str
    status: str
    replaced_by: int | None = None
    #: A person's name, ``agent`` or ``checker``; empty if the caller named nobody.
    by: str = ""
    reason: str = ""
    #: The statement whose arrival caused the change, if one did.
    caused_by: int | None = None
    #: The conflict whose decision caused the change, if one did.
    conflict: int | None = None


@dataclass(frozen=True, slots=True)
class Capture:
    """Something a person said, kept until it has been turned into statements.

    It carries everything the extraction needs later, so that it can be replayed after
    a restart: the text, who said it in which session, where that session worked,
    when it was said, and how the session reaches its model.
    """

    text: str
    author: str = ""
    session: str = ""
    #: The node the session worked on; None stands for the graph's default focus.
    focus: str | None = None
    #: When it was said; None on the way in means now.
    said_at: float | None = None
    #: Routing variables of the session's environment, for ``provider: auto``.
    routing: dict[str, str] = field(default_factory=dict)
    id: int = 0
    #: Extractions that failed so far, and what the last one failed with.
    attempts: int = 0
    last_error: str = ""
    #: Set aside after repeated failure: it waits for a person to retry or drop it.
    parked: bool = False


@dataclass(frozen=True, slots=True)
class AspectUse:
    """How much active statements use one aspect and view."""

    aspect: str
    view: str
    statements: int
    #: How many of them were written as a free aspect - one the ontology did not declare then.
    free: int
    #: A few of the values, newest first.
    examples: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        return aspect_label(self.aspect, self.view)


@dataclass(frozen=True, slots=True)
class Edge:
    """A typed link between two nodes. It exists because of exactly one statement."""

    source: str
    type: str
    target: str
    statement: int
    id: int = 0
    active: bool = True


@dataclass(frozen=True, slots=True)
class Section:
    """One retrievable piece of a document."""

    id: int
    document: str
    index: int
    heading: str
    text: str
    title: str = ""
    node: str | None = None


@dataclass(frozen=True, slots=True)
class Document:
    key: str
    title: str
    text: str
    node: str | None = None
    version: int = 1
    digest: str = ""
    author: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0


@dataclass(frozen=True, slots=True)
class Conflict:
    id: int
    kind: str
    statements: tuple[int, ...]
    status: str = "open"
    note: str = ""
    #: The statement that holds (``winner``) or that the others were merged into (``merged``).
    winner: int | None = None
    created_at: float = 0.0
    resolved_at: float | None = None
    #: One of ``ASSESSMENTS``, or empty while the checker has not looked.
    assessment: str = ""
    #: One of ``OUTCOMES`` once the conflict is closed; empty if nobody said how it ended.
    outcome: str = ""
    #: Who decided: a person's name or ``agent``; empty if nobody was named or nothing was decided.
    decided_by: str = ""

    @property
    def open(self) -> bool:
        return self.status == "open"


@dataclass(frozen=True, slots=True)
class CheckedPair:
    """Two statements that were compared, and what came of it. ``a`` is the older one."""

    a: int
    b: int
    verdict: str
    #: ``checker``, or the person who declared it; empty if nobody was named.
    by: str = ""
    at: float = 0.0


@dataclass(frozen=True, slots=True)
class Hit:
    """A search result: which item, and how well it matched (higher is better)."""

    id: int
    score: float


@dataclass(frozen=True, slots=True)
class Neighborhood:
    """The surroundings of a node as far as depth and fan-out limits allow."""

    start: str
    nodes: tuple[tuple[Node, int], ...]  # (node, hop distance), stable order
    edges: tuple[Edge, ...]
    truncated: dict[str, int] = field(default_factory=dict)
