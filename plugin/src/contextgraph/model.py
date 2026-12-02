"""Domain objects. The store hands these out and takes them in, never rows or SQL."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .constants import (
    DEFAULT_KIND,
    DEFAULT_MODALITY,
    SOURCE_EXTRACTION,
    SOURCE_HUMAN,
    STATUS_ACTIVE,
)
from .text import name_key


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
    winner: int | None = None
    created_at: float = 0.0
    resolved_at: float | None = None

    @property
    def open(self) -> bool:
        return self.status == "open"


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
