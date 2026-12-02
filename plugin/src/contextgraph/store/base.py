"""The GraphStore contract.

All core logic (placement, validation, focus, slot check, reading) works against
this interface only. v1 ships one implementation on SQLite; a remote graph
behind an API can implement the same contract later without touching the core.

Rules of the contract:

* The store hands out and takes in domain objects, never rows or SQL.
* Vectors are computed outside and passed in.
* Nothing is deleted: statements only change their status.
* Only active statements are searchable; a status change takes effect at once.
* Writes that belong together run inside ``transaction()``.

Three more that the core relies on without asking:

* Inside ``transaction()`` nobody else writes. The write path reads a slot,
  decides and writes; that is only right if what it read still holds when it
  writes.
* Statement ids rise with the order of writing. "Older" is "has the lower id":
  the checker compares a statement with older ones only, and the check queue is
  worked off in that order.
* A statement without a vector is missing from every answer about similarity -
  it is left out, never scored 0. Callers tell "not similar" from "not
  comparable" by that.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Collection, Iterable, Sequence
from contextlib import AbstractContextManager
from typing import Literal

import numpy as np

from ..errors import ContextGraphError
from ..model import (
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
)

Direction = Literal["out", "in", "both"]

#: Pseudo edge type for the hierarchy in neighbourhoods (child -> parent).
HIERARCHY_EDGE = "CHILD_OF"


class StoreError(ContextGraphError):
    """A request the store cannot fulfil (cycle, duplicate id, a file it cannot read ...).

    What a request names and the store does not have is ``errors.NotFound``, as everywhere else.
    """


class GraphStore(ABC):
    # --- lifecycle ---------------------------------------------------------------

    @abstractmethod
    def transaction(self) -> AbstractContextManager[None]:
        """Group writes: all of them happen, or none. Re-entrant.

        While it is open, no other thread or caller writes to this store: what is
        read inside still holds when it is written.
        """

    @abstractmethod
    def close(self) -> None: ...

    # --- nodes -------------------------------------------------------------------

    @abstractmethod
    def get_node(self, node_id: str) -> Node | None: ...

    @abstractmethod
    def find_nodes(
        self,
        *,
        name: str | None = None,
        alias: str | None = None,
        pattern: str | None = None,
        type: str | None = None,
        limit: int = 50,
    ) -> list[Node]:
        """Nodes by exact name, exact alias or a regular expression over id, name and aliases.

        Names and aliases are compared ignoring case, accents and punctuation.
        Several criteria are combined with AND.
        """

    @abstractmethod
    def lookup(self, keys: Iterable[str]) -> dict[str, list[Node]]:
        """Batch form of name/alias lookup for already normalized keys (``text.match_key``)."""

    @abstractmethod
    def nodes(
        self, *, type: str | None = None, unassigned: bool | None = None, scaffold: bool | None = None
    ) -> list[Node]: ...

    @abstractmethod
    def create_node(self, node: Node) -> Node: ...

    @abstractmethod
    def update_node(
        self,
        node_id: str,
        *,
        name: str | None = None,
        type: str | None = None,
        aliases: Sequence[str] | None = None,
        description: str | None = None,
        scaffold: bool | None = None,
    ) -> Node: ...

    @abstractmethod
    def move_node(self, node_id: str, parent_id: str) -> Node:
        """Hang a node (with its subtree) below another parent. Cycles are refused."""

    @abstractmethod
    def mark_unassigned(self, node_id: str, unassigned: bool = True) -> Node: ...

    @abstractmethod
    def remove_empty_node(self, node_id: str) -> bool:
        """Drop a node that carries nothing (no statements, children, edges, documents)."""

    # What a person does to a node afterwards. Each is one transaction and leaves a journal
    # entry with ``by``. A scaffold node has its name and aliases from scaffold.yaml: the
    # three calls that change them refuse it, so that the next load of the files cannot
    # silently take back what somebody did by hand.

    @abstractmethod
    def add_alias(self, node_id: str, alias: str, *, by: str = "") -> Node:
        """Let a node be found under one more name. A name it is known under already changes nothing."""

    @abstractmethod
    def remove_alias(self, node_id: str, alias: str, *, by: str = "") -> Node: ...

    @abstractmethod
    def rename_node(self, node_id: str, name: str, *, by: str = "") -> Node:
        """Give a node another name. Its id stays, and the old name stays as an alias."""

    @abstractmethod
    def merge_node(self, node_id: str, into: str, *, by: str = "", reference_aspects: Collection[str] = ()) -> Node:
        """Make two nodes one: ``node_id`` goes, ``into`` gets what it carried. Returns ``into``.

        Statements of every status, documents, edges and children move. The names of the
        node that goes - name, aliases, id - become aliases of the other one, unless that is
        a scaffold node (its names are set in scaffold.yaml). Captures that wait with the
        old node as their focus follow. A scaffold node is never merged away.

        ``reference_aspects`` are the aspects whose values name nodes - the caller knows the
        ontology, the store does not. Their statements keep comparing right: where a
        comparison key (``model.reference_key``) named the node that goes, it now names
        the other one. An edge between the two nodes would point from the node to itself
        and is dropped.

        Two statements may now stand on one slot that never met in a slot check, and a
        child may hang below a parent of another type than before: both are the caller's
        to look at.
        """

    @abstractmethod
    def ancestors(self, node_id: str) -> list[Node]:
        """The chain upward, nearest first, ending with the root. Excludes the node itself."""

    @abstractmethod
    def children(self, node_id: str) -> list[Node]: ...

    @abstractmethod
    def descendants(self, node_id: str) -> list[Node]:
        """The whole subtree below a node, breadth first. Excludes the node itself."""

    @abstractmethod
    def node_load(self, node_ids: Collection[str]) -> dict[str, int]:
        """How much hangs directly on each node: statements of any status plus documents."""

    # --- statements --------------------------------------------------------------

    @abstractmethod
    def add_statement(
        self, draft: StatementDraft, vector: np.ndarray | None = None, *, by: str = "", reason: str = ""
    ) -> Statement:
        """Store a statement. Its id is higher than that of every statement written before.

        One that is written in another status than ``active`` starts its history with
        that: ``by`` whom and for what ``reason`` it never stood.
        """

    @abstractmethod
    def get_statement(self, statement_id: int) -> Statement | None: ...

    @abstractmethod
    def get_statements(self, statement_ids: Iterable[int]) -> list[Statement]:
        """Statements in the order asked for; unknown ids are skipped."""

    @abstractmethod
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
        """Change the status. Leaving ``active`` removes the statement from every index and
        deactivates the edges it created; returning to ``active`` restores both.

        Every change goes into the statement's history, which is never shortened: ``by``
        whom (a person's name, ``agent``, ``checker``), for what ``reason``, and which
        statement (``caused_by``) or decision (``conflict``) brought it about. What the
        caller does not say is recorded as unknown. A call that changes nothing records nothing.
        """

    @abstractmethod
    def history(
        self,
        *,
        statement: int | None = None,
        node: str | None = None,
        aspect: str | None = None,
        view: str | None = None,
        limit: int | None = None,
    ) -> list[StatusChange]:
        """Status changes, oldest first: of one statement, of the statements on a node, or -
        with ``aspect`` and ``view`` as in ``statements_for`` - of a slot. Several conditions
        all have to hold; ``limit`` keeps the latest entries."""

    @abstractmethod
    def statements_for(
        self,
        node_ids: Collection[str] | None,
        *,
        active_only: bool = True,
        aspect: str | None = None,
        view: str | None = None,
    ) -> list[Statement]:
        """Statements hanging on any of the nodes (``None``: on all nodes), oldest first;
        optionally restricted to one aspect and view."""

    @abstractmethod
    def search_text(
        self, query: str, *, scope: Collection[str] | None = None, limit: int = 40, expand: Sequence[str] = ()
    ) -> list[Hit]:
        """Full-text search over active statements, best first. ``scope`` restricts to nodes."""

    @abstractmethod
    def search_vector(
        self, vector: np.ndarray, *, scope: Collection[str] | None = None, limit: int = 40
    ) -> list[Hit]:
        """Nearest active statements by cosine similarity, best first."""

    @abstractmethod
    def similarities(self, vector: np.ndarray, statement_ids: Collection[int]) -> dict[int, float]:
        """Cosine similarity of ``vector`` to specific active statements.

        Statements that are unknown, not active or have no vector are left out.
        """

    @abstractmethod
    def term_statistics(self, terms: Collection[str]) -> tuple[int, dict[str, int]]:
        """(number of active statements, in how many of them each normalized term occurs)."""

    @abstractmethod
    def contains_phrase(self, phrase: str) -> bool:
        """True if an active statement or a current document section contains these words in sequence."""

    @abstractmethod
    def aspect_usage(self, *, except_aspects: Collection[str] = (), limit: int | None = None) -> list[AspectUse]:
        """The aspects (per view) that active statements use, most used first.

        ``except_aspects`` leaves aspects out by name, compared as in ``statements_for``.
        Which aspects are declared is the caller's knowledge: the store only knows how
        each statement was marked when it was written.
        """

    @abstractmethod
    def counts(self) -> dict[str, int]:
        """Totals for status displays: nodes, statements per status, edges, documents, conflicts,
        and what waits or is parked in the queues."""

    # --- vectors -----------------------------------------------------------------

    @abstractmethod
    def missing_vectors(self, limit: int) -> tuple[list[Statement], list[Section]]:
        """What has no vector: statements of any status and document sections, oldest first,
        at most ``limit`` of each. Costs nothing when nothing is missing."""

    @abstractmethod
    def replace_vectors(self, statements: dict[int, np.ndarray], sections: dict[int, np.ndarray]) -> None:
        """Store the vectors of these statements and sections in place of what they had.

        Ids the store does not have are passed over. Statements that are not active keep
        their vector for the day they return. Every vector of a store has one dimension.
        """

    @abstractmethod
    def clear_vectors(self) -> int:
        """Drop every stored vector: the model they came from is no longer the one in use,
        and vectors of two models compare nothing. After that another dimension may come in.

        Returns the id of the newest statement that had a vector (0 if none had one):
        whatever was written after it has never been embedded.
        """

    # --- edges -------------------------------------------------------------------

    @abstractmethod
    def add_edge(self, edge: Edge) -> Edge: ...

    @abstractmethod
    def edges_of(self, node_ids: Collection[str], *, direction: Direction = "both") -> list[Edge]:
        """Active edges that start or end at any of the nodes."""

    @abstractmethod
    def neighbors(self, node_id: str, *, depth: int = 1, max_fanout: int = 25, max_nodes: int = 60) -> Neighborhood:
        """Surroundings of a node over edges and the hierarchy. Nodes with more than
        ``max_fanout`` connections are listed but not expanded further."""

    # --- documents ---------------------------------------------------------------

    @abstractmethod
    def put_document(
        self,
        document: Document,
        sections: Sequence[tuple[str, str]],
        vectors: np.ndarray | None = None,
    ) -> Document:
        """Store a document with its sections ``(heading, text)``. Changed text creates a new
        version and keeps the old one; unchanged text only updates title and node."""

    @abstractmethod
    def get_document(self, key: str, *, version: int | None = None) -> Document | None: ...

    @abstractmethod
    def list_documents(self) -> list[Document]:
        """Documents without their text, newest first."""

    @abstractmethod
    def sections_of(self, key: str) -> list[Section]: ...

    @abstractmethod
    def get_sections(self, section_ids: Iterable[int]) -> list[Section]: ...

    @abstractmethod
    def search_documents(
        self,
        *,
        query: str | None = None,
        vector: np.ndarray | None = None,
        scope: Collection[str] | None = None,
        limit: int = 40,
        expand: Sequence[str] = (),
    ) -> list[Hit]:
        """Sections by full text (``query``) or by similarity (``vector``), best first.

        ``scope`` keeps sections of documents that are assigned to one of the nodes
        or to no node at all.
        """

    # --- conflicts ---------------------------------------------------------------

    @abstractmethod
    def open_conflict(self, kind: str, statement_ids: Sequence[int], note: str = "") -> Conflict:
        """Open a conflict between statements; an identical open conflict is returned as is."""

    @abstractmethod
    def join_conflict(self, conflict_id: int, statement_ids: Collection[int]) -> Conflict:
        """Add statements to an open conflict; those that are part of it already stay as they are.

        With a new statement in it the conflict is another one than the checker assessed:
        its assessment is taken back.
        """

    @abstractmethod
    def assess_conflict(self, conflict_id: int, assessment: str) -> Conflict:
        """Note what the checker thinks of an open conflict: one of ``model.ASSESSMENTS``, or
        '' to take it back. The conflict stays open - only a decision closes it. One that was
        closed in the meantime is returned as it is."""

    @abstractmethod
    def get_conflict(self, conflict_id: int) -> Conflict | None: ...

    @abstractmethod
    def list_conflicts(
        self,
        *,
        open_only: bool = True,
        statements: Collection[int] | None = None,
        assessment: str | None = None,
        by_assessment: bool = False,
    ) -> list[Conflict]:
        """Conflicts in the order they were opened. With ``statements``, only those that
        involve at least one of them; with ``assessment``, only those the checker assessed
        so ('' for those it has not looked at). ``by_assessment`` puts first what needs a
        person most (``model.ASSESSMENT_ORDER``)."""

    @abstractmethod
    def conflicts_of(self, statement_ids: Collection[int]) -> dict[int, int]:
        """statement id -> id of an open conflict it is part of."""

    @abstractmethod
    def resolve_conflict(
        self, conflict_id: int, winner: int | None = None, note: str = "", *, outcome: str | None = None, by: str = ""
    ) -> Conflict:
        """Close an open conflict and record how it ended and who decided.

        ``outcome`` is one of ``model.OUTCOMES``: a ``winner`` holds; ``all hold``, and every
        pair of the statements is remembered as compatible (see ``pair_verdicts``); they
        were ``merged`` into ``winner`` as saying the same; or the matter ``settled``
        without a decision. Left out, a ``winner`` makes it that statement's, and no winner
        leaves the outcome unknown. Statuses of the statements are the caller's job.
        """

    # --- the capture queue ---------------------------------------------------------

    @abstractmethod
    def enqueue_capture(self, capture: Capture) -> Capture:
        """Keep what was said until it has been extracted. Returns it with its number and time.

        A number names one capture for good: it is never given to another one.
        """

    @abstractmethod
    def pending_captures(self, limit: int = 50) -> list[Capture]:
        """The captures that wait for their extraction, oldest first. Parked ones are not among them."""

    @abstractmethod
    def finish_capture(self, capture_id: int) -> None:
        """The capture has been worked off: it leaves the queue. Finishing one that is gone is no error."""

    @abstractmethod
    def fail_capture(self, capture_id: int, error: str, *, park_after: int | None = None) -> Capture:
        """Count a failed attempt and keep what it failed with.

        The capture stays pending - unless ``park_after`` is given and this was at least
        that many attempts: then it is parked, so that it cannot hold up the others, and
        waits for a person. Without ``park_after`` it is retried for ever (a model that
        cannot be reached is not the capture's fault).
        """

    @abstractmethod
    def parked_captures(self) -> list[Capture]:
        """The captures set aside after repeated failure, oldest first."""

    @abstractmethod
    def retry_capture(self, capture_id: int) -> Capture:
        """Let a capture wait for its extraction again, with no attempts counted against it."""

    @abstractmethod
    def drop_capture(self, capture_id: int, *, by: str = "") -> Capture:
        """Remove a capture for good because a person wants it gone. Returns what was dropped.

        The journal notes that it happened and who did it - not the words: whoever drops a
        capture may want exactly those gone.
        """

    # --- checker bookkeeping -----------------------------------------------------

    @abstractmethod
    def enqueue_check(self, statement_id: int) -> None:
        """Let a statement wait for the checker. One that waits already stays as it is;
        one that was parked waits again, with no failures counted against it."""

    @abstractmethod
    def pending_checks(self, limit: int = 50) -> list[int]:
        """The statements that wait for the checker, oldest first. Parked ones are not among them."""

    @abstractmethod
    def finish_check(self, statement_id: int) -> None: ...

    @abstractmethod
    def fail_check(self, statement_id: int, error: str, *, park_after: int | None = None) -> int:
        """Count a failed check of a waiting statement and keep what it failed with; returns
        how often it has failed now (0 if the statement does not wait).

        The statement keeps waiting - unless ``park_after`` is given and this was at least
        that many failures: then it is parked, so that the statements behind it get their
        turn. Without ``park_after`` it is tried for ever.
        """

    @abstractmethod
    def parked_checks(self) -> dict[int, str]:
        """statement id -> what its check failed with last, for every check that was parked."""

    @abstractmethod
    def record_pair(self, a: int, b: int, verdict: str, *, by: str = "") -> None:
        """Keep what came of comparing two statements, and who said so (``checker``, a
        person). A pair has one verdict: the last one. Pairs are never trimmed."""

    @abstractmethod
    def checked_pairs(self, statement_id: int) -> set[int]:
        """Ids of statements this one has already been compared with."""

    @abstractmethod
    def pair_verdicts(self, statement_id: int) -> dict[int, str]:
        """other statement -> the verdict on the pair, for everything this statement was compared with."""

    @abstractmethod
    def recorded_pairs(self, *, verdict: str | None = None) -> list[CheckedPair]:
        """Every pair that was compared, in the order of the statements; with ``verdict``, only pairs judged so."""

    # --- journal and metadata ----------------------------------------------------

    @abstractmethod
    def log(self, kind: str, data: dict) -> None:
        """Append to the journal: what the code decided and why (rejections, supersessions ...).

        The journal is a working log and may be shortened - but only kind by kind, so that
        the entries written by the thousand cannot push out the rare ones. What has to
        last is not kept here: status changes have their history, compared pairs their record.
        """

    @abstractmethod
    def journal(self, *, kind: str | None = None, limit: int = 50) -> list[dict]:
        """The newest entries, newest first: the logged data plus ``id``, ``at`` and ``kind`` of
        the entry. Data under one of these three names is shadowed by the entry's own."""

    @abstractmethod
    def get_meta(self, key: str) -> str | None: ...

    @abstractmethod
    def set_meta(self, key: str, value: str) -> None: ...
