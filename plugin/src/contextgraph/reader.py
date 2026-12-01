"""The read path: which stored statements matter for this prompt. No model, a few milliseconds.

1. Recognize the nodes and glossary terms the prompt names.
2. Candidates: the focus subgraph, plus named nodes with their chain upward (soft mode).
3. Rank: full text and vectors fused by Reciprocal Rank Fusion, a bonus for named nodes
   and the focus, rules of the current activity along the chain, source weight on top.
   Single-valued statements overridden further down the chain drop out.
4. Deduplicate: what this session has already seen and has not changed is not repeated.
5. Cut: at most ``max_statements``, only above ``min_relevance``. Possibly nothing.

Relevance is a number between 0 and 1. Rank fusion alone cannot provide that -
the best of a bad lot still ranks first - so the fused rank is scaled by how
much absolute evidence a statement has: its cosine similarity to the prompt or
the share of the prompt's informative words it contains.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .activity import ActivityEstimator, Intent
from .constants import NORMATIVE_KINDS, RANK_DEPTH, ROOT_ID, RRF_K, SOURCE_WEIGHT, STATUS_MERGED
from .embedding import EmbeddingUnavailable
from .focus import FocusScope, focus_scope
from .graph import Graph
from .model import Node, Section, Statement
from .recognition import Recognized, Recognizer
from .text import content_tokens, match_key, tokens

MAX_GLOSSARY_TERMS = 6
MAX_GLOSSARY_STATEMENTS = 2
MAX_EXPANSION_TERMS = 4
MAX_SECTIONS = 3
MAX_UPDATES = 5
#: Per chain node, at most this many statements enter the scoring (hub protection).
MAX_PER_CHAIN_NODE = 150


@dataclass(frozen=True, slots=True)
class Tuning:
    """Ranking weights. Calibrated on the development world, frozen for acceptance."""

    #: Evidence is the cosine similarity or the lexical coverage of a statement, whichever
    #: is higher. Below the floor it counts as none, from ``full_evidence`` on in full.
    evidence_floor: float = 0.35
    full_evidence: float = 0.55
    #: Bonus for statements on a node the prompt names.
    mention: float = 0.30
    #: When the prompt names nodes, a mere text match on an unrelated node keeps only this
    #: share of its score: the question is about what was named, not about look-alikes.
    elsewhere: float = 0.3
    #: Bonus for statements on the focus node / elsewhere in an explicitly set focus.
    focus_node: float = 0.10
    focus_scope: float = 0.05
    #: Rules of the current activity on the chain of the place of work. High enough that an
    #: applicable rule passes ``min_relevance`` on its own, whatever its source, and ranks
    #: with the best text matches.
    activity: float = 1.0
    #: Facts get this share of the activity bonus; they describe, rules prescribe.
    activity_fact_share: float = 0.4
    #: Each step up the chain costs a rule this share of its activity bonus - the nearer rule
    #: ranks first - but never more than down to ``chain_floor``: depth must not decide
    #: whether a rule that applies is shown at all.
    chain_decay: float = 0.03
    chain_floor: float = 0.75
    #: Document sections need this much relevance, regardless of the graph setting.
    min_section_relevance: float = 0.45
    section_link_bonus: float = 0.08

    def evidence(self, value: float) -> float:
        """Map raw evidence onto 0..1."""
        span = self.full_evidence - self.evidence_floor
        return min(1.0, max(0.0, (value - self.evidence_floor) / span))


def fuse(*rankings: list) -> dict[int, float]:
    """Reciprocal Rank Fusion of ranked hit lists, scaled so that being first in every
    non-empty list gives 1.0."""
    used = [hits for hits in rankings if hits]
    fused: dict[int, float] = {}
    for hits in used:
        for rank, hit in enumerate(hits):
            fused[hit.id] = fused.get(hit.id, 0.0) + 1.0 / (RRF_K + rank + 1)
    best = len(used) / (RRF_K + 1)
    return {key: value / best for key, value in fused.items()}


@dataclass(frozen=True, slots=True)
class Scored:
    statement: Statement
    relevance: float
    signals: dict[str, float] = field(default_factory=dict, compare=False)


@dataclass(slots=True)
class SessionMemory:
    """What one session has already been given. Lives as long as the session's context does."""

    statements: dict[int, bool] = field(default_factory=dict)  # id -> shown with a conflict warning
    sections: set[tuple[int, int]] = field(default_factory=set)  # (section id, document version)

    def seen(self, statement: Statement, in_conflict: bool) -> bool:
        return self.statements.get(statement.id) == in_conflict

    def remember(self, statement: Statement, in_conflict: bool) -> None:
        self.statements[statement.id] = in_conflict

    def clear(self) -> None:
        self.statements.clear()
        self.sections.clear()


@dataclass(slots=True)
class Reading:
    """Everything the read path found for one prompt, ready for formatting."""

    focus: FocusScope
    explicit_focus: bool
    statements: list[Scored] = field(default_factory=list)
    glossary: list[tuple[Node, list[Statement]]] = field(default_factory=list)
    sections: list[tuple[Section, float]] = field(default_factory=list)
    #: Statements this session was given earlier that no longer hold: (old, replacement or None).
    updates: list[tuple[Statement, Statement | None]] = field(default_factory=list)
    unknown: tuple[str, ...] = ()
    mentioned: list[Node] = field(default_factory=list)
    conflicts: dict[int, int] = field(default_factory=dict)
    intent: Intent = field(default_factory=Intent)
    milliseconds: float = 0.0
    degraded: str = ""

    @property
    def empty(self) -> bool:
        return not (self.statements or self.glossary or self.sections or self.updates or self.unknown)


class Reader:
    def __init__(self, graph: Graph, tuning: Tuning | None = None):
        self.graph = graph
        self.store = graph.store
        self.tuning = tuning or Tuning()
        self.recognizer = Recognizer(graph.store, graph.ontology)
        self.activities = ActivityEstimator()

    # --- entry point -------------------------------------------------------------

    def read(
        self,
        text: str,
        *,
        focus: str | None = None,
        memory: SessionMemory | None = None,
        limit: int | None = None,
        min_relevance: float | None = None,
        sections: int = MAX_SECTIONS,
        search: bool = False,
    ) -> Reading:
        """Find what matters for a prompt. With ``memory``, already shown statements are left
        out and remembered. An explicit ``search`` (``cg_search``) is read as a question:
        it finds what matches, it does not ask for the rules of some work."""
        started = time.perf_counter()
        behavior = self.graph.behavior
        limit = behavior.max_statements if limit is None else limit
        threshold = behavior.min_relevance if min_relevance is None else min_relevance
        explicit = focus is not None and self.store.get_node(focus) is not None and focus != ROOT_ID
        scope = focus_scope(self.store, focus if explicit else self.graph.default_focus())
        reading = Reading(focus=scope, explicit_focus=explicit)

        recognized = self.recognizer.recognize(text, scope)
        mentioned = self._visible(recognized, scope, behavior.focus_mode)
        reading.mentioned = mentioned
        reading.unknown = recognized.unknown
        glossary_types = self.graph.ontology.glossary_types
        terms = [n for n in mentioned if n.type in glossary_types][:MAX_GLOSSARY_TERMS]
        named = self.recognizer.deepest([n for n in mentioned if n.type not in glossary_types])

        vector = self._embed(text, reading)
        reading.intent = self.activities.estimate(text, recognized.residual, search=search)
        candidates = self._candidate_nodes(scope, mentioned)
        expansion = self._expansion(terms, text)

        glossary_ids = self._glossary(terms, memory, reading)
        ranked = self._rank(text, vector, scope, explicit, named, candidates, expansion, reading.intent)
        reading.conflicts = self.store.conflicts_of([s.statement.id for s in ranked])
        for scored in ranked:
            statement = scored.statement
            if len(reading.statements) >= limit or scored.relevance < threshold:
                break
            if statement.id in glossary_ids:
                continue
            in_conflict = statement.id in reading.conflicts
            if memory is not None and memory.seen(statement, in_conflict):
                continue
            reading.statements.append(scored)
        if sections:
            reading.sections = self._sections(text, vector, candidates, named, scope, expansion, memory, sections)
        if memory is not None:
            reading.updates = self._updates(memory)  # before the new ones are remembered
            for scored in reading.statements:
                memory.remember(scored.statement, scored.statement.id in reading.conflicts)
        reading.milliseconds = (time.perf_counter() - started) * 1000
        return reading

    # --- candidates --------------------------------------------------------------

    def _visible(self, recognized: Recognized, scope: FocusScope, mode: str) -> list[Node]:
        """Named nodes the session may see: with a hard focus, only those inside it."""
        nodes = recognized.nodes
        if mode == "hard" and not scope.everything:
            nodes = [n for n in nodes if n.id in scope]
        return nodes

    def _candidate_nodes(self, scope: FocusScope, mentioned: list[Node]) -> set[str] | None:
        """The nodes whose statements may be shown; None means the whole graph."""
        if scope.everything:
            return None
        nodes = set(scope.nodes)
        for node in mentioned:  # soft mode; in hard mode these are already inside the scope
            nodes.add(node.id)
            nodes.update(a.id for a in self.store.ancestors(node.id))
        return nodes

    def _embed(self, text: str, reading: Reading) -> np.ndarray | None:
        if self.graph.embedder is None:
            reading.degraded = "no embedding model; full-text search only"
            return None
        try:
            return self.graph.embedder.embed_one(text)
        except EmbeddingUnavailable as error:
            reading.degraded = f"embedding model unavailable ({error}); full-text search only"
            return None

    @staticmethod
    def _expansion(terms: list[Node], text: str) -> list[str]:
        """Other names of the glossary terms in the prompt, as extra search words."""
        present = set(tokens(text))
        extra: dict[str, None] = {}
        for term in terms:
            for name in (term.name, *term.aliases):
                if not set(tokens(name)) <= present:
                    extra.setdefault(name)
        return list(extra)[:MAX_EXPANSION_TERMS]

    # --- glossary ----------------------------------------------------------------

    def _glossary(self, terms: list[Node], memory: SessionMemory | None, reading: Reading) -> set[int]:
        """Definitions of the glossary terms in the prompt. Returns the ids used, shown or not."""
        used: set[int] = set()
        for term in terms:
            statements = self.store.statements_for([term.id])
            statements.sort(key=lambda s: (_is_definition(s), SOURCE_WEIGHT.get(s.source, 0.0), s.id), reverse=True)
            chosen = statements[:MAX_GLOSSARY_STATEMENTS]
            used.update(s.id for s in chosen)
            fresh = [s for s in chosen if memory is None or not memory.seen(s, False)]
            if fresh:
                reading.glossary.append((term, fresh))
                if memory is not None:
                    for statement in fresh:
                        memory.remember(statement, False)
        return used

    # --- ranking -----------------------------------------------------------------

    def _rank(
        self,
        text: str,
        vector: np.ndarray | None,
        scope: FocusScope,
        explicit_focus: bool,
        named: list[Node],
        candidates: set[str] | None,
        expansion: list[str],
        intent: Intent,
    ) -> list[Scored]:
        tuning = self.tuning
        text_hits = self.store.search_text(text, scope=candidates, limit=RANK_DEPTH, expand=expansion)
        vector_hits = [] if vector is None else self.store.search_vector(vector, scope=candidates, limit=RANK_DEPTH)
        fused = fuse(text_hits, vector_hits)

        # Where the work happens: the chain of every named node, and the focus chain if a focus
        # was set or nothing is named. Rules on these chains apply to the work at hand.
        named_chains = [[node.id, *(a.id for a in self.store.ancestors(node.id))] for node in named]
        chains = [*named_chains, list(scope.chain)] if explicit_focus or not named else named_chains
        distance: dict[str, int] = {}
        for chain in chains:
            for steps, node_id in enumerate(chain):
                distance[node_id] = min(steps, distance.get(node_id, steps))
        named_ids = {node.id for node in named}
        related = self._related(named, named_chains)

        pool: dict[int, Statement] = {s.id: s for s in self.store.get_statements(fused)}
        for node_id in distance:
            on_node = self.store.statements_for([node_id])
            if len(on_node) > MAX_PER_CHAIN_NODE and node_id not in named_ids:
                on_node = self._most_useful(on_node, vector, intent)
            pool.update((s.id, s) for s in on_node)
        hidden = self._overridden(pool.values(), chains)

        similarity = {hit.id: hit.score for hit in vector_hits}
        missing = [i for i in pool if i not in similarity]
        if vector is not None and missing:
            similarity.update(self.store.similarities(vector, missing))
        # Only full-text hits can contain words of the prompt; the others need no look.
        coverage = self._coverage(text, [pool[hit.id] for hit in text_hits if hit.id in pool], named)

        scored: list[Scored] = []
        for statement in pool.values():
            if statement.id in hidden:
                continue
            semantic = max(0.0, similarity.get(statement.id, 0.0))
            lexical = coverage.get(statement.id, 0.0)
            rank_score = fused.get(statement.id, 0.0)
            signals = {
                "semantic": semantic,
                "lexical": lexical,
                "rank": rank_score,
                "text": rank_score * tuning.evidence(max(semantic, lexical)),
            }
            # Bonuses for the named node and the focus are for questions only: in a work order
            # they would push facts about the place of work ahead of the rules that apply there.
            if statement.node in named_ids:
                if not intent.work_order:
                    signals["mention"] = tuning.mention
            elif related is not None and statement.node not in related:
                signals["text"] *= tuning.elsewhere
            if explicit_focus and statement.node in scope and not intent.work_order:
                signals["focus"] = tuning.focus_node if statement.node == scope.focus else tuning.focus_scope
            steps = distance.get(statement.node)
            if steps is not None and intent.weights:
                share = 1.0 if statement.kind in NORMATIVE_KINDS else tuning.activity_fact_share
                nearness = max(tuning.chain_floor, 1.0 - tuning.chain_decay * steps)
                weight = intent.weight(statement.activity) * share * nearness
                if weight > 0:
                    signals["activity"] = tuning.activity * weight
            total = signals["text"] + signals.get("mention", 0.0) + signals.get("focus", 0.0) + signals.get("activity", 0.0)
            signals["total"] = SOURCE_WEIGHT.get(statement.source, 0.75) * total
            scored.append(Scored(statement, min(1.0, signals["total"]), signals))
        depth = {node_id: len(self.store.ancestors(node_id)) for node_id in {s.statement.node for s in scored}}
        # Order by the uncapped sum: several signals together may exceed 1, and among the
        # best matches the order is exactly what matters.
        scored.sort(key=lambda s: (-round(s.signals["total"], 6), -depth[s.statement.node], -s.statement.id))
        return scored

    def _related(self, named: list[Node], chains: list[list[str]]) -> set[str] | None:
        """Nodes that belong to what the prompt names: the named nodes, their chains and
        subtrees, and what is one edge away. None if the prompt names nothing."""
        if not named:
            return None
        related = {node_id for chain in chains for node_id in chain}
        for node in named:
            related.update(d.id for d in self.store.descendants(node.id))
        for edge in self.store.edges_of([node.id for node in named]):
            related.update((edge.source, edge.target))
        return related

    def _most_useful(self, statements: list[Statement], vector: np.ndarray | None, intent: Intent) -> list[Statement]:
        """From a crowded node keep what the activity calls for, then what reads closest to the prompt."""
        similarity = {} if vector is None else self.store.similarities(vector, [s.id for s in statements])

        def usefulness(statement: Statement) -> tuple[float, float, int]:
            rule = statement.kind in NORMATIVE_KINDS
            return (intent.weight(statement.activity) if rule else 0.0, similarity.get(statement.id, 0.0), statement.id)

        return sorted(statements, key=usefulness, reverse=True)[:MAX_PER_CHAIN_NODE]

    @staticmethod
    def _overridden(statements, chains: list[list[str]]) -> set[int]:
        """Single-valued statements that a more specific node on the same chain overrides.

        For one aspect, the deepest node of a chain that says something valid wins;
        the same aspect on higher nodes is hidden. A statement that sits on several
        chains is hidden only if every one of them overrides it.
        """
        by_node: dict[str, list[Statement]] = {}
        for statement in statements:
            if statement.cardinality == "single" and statement.modality == "valid":
                by_node.setdefault(statement.node, []).append(statement)
        hidden_in: dict[int, int] = {}
        on_chains: dict[int, int] = {}
        for chain in chains:
            decided: set[tuple[str, str]] = set()
            for node_id in chain:  # nearest first
                here = by_node.get(node_id, ())
                for statement in here:
                    on_chains[statement.id] = on_chains.get(statement.id, 0) + 1
                    if (statement.aspect.lower(), statement.view.lower()) in decided:
                        hidden_in[statement.id] = hidden_in.get(statement.id, 0) + 1
                decided.update((s.aspect.lower(), s.view.lower()) for s in here)
        return {statement_id for statement_id, count in hidden_in.items() if count == on_chains[statement_id]}

    def _coverage(self, text: str, statements, named: list[Node]) -> dict[int, float]:
        """Share of the prompt's informative words (weighted by rarity) that a statement contains.

        Words that only name a recognized node are left out: being about the right
        node is rewarded separately and is no evidence for answering the question.
        For statements on a named node, words the graph has never seen are left out
        as well - there the question is anchored, and a foreign-language "aktuelle"
        must not dilute the one word that names the aspect.
        """
        name_words = {word for node in named for name in (node.name, node.id, *node.aliases) for word in tokens(name)}
        words = [w for w in dict.fromkeys(content_tokens(text)) if w not in name_words]
        if not words:
            return {}
        total, frequency = self.store.term_statistics(words)
        weight = {w: math.log(1.0 + total / (frequency.get(w, 0) + 0.5)) for w in words}
        everything = sum(weight.values())
        known = sum(weight[w] for w in words if frequency.get(w))
        named_ids = {node.id for node in named}
        coverage: dict[int, float] = {}
        for statement in statements:
            present = set(tokens(f"{statement.text} {statement.aspect} {statement.view} {statement.value}"))
            matched = sum(weight[w] for w in words if w in present)
            scale = known if statement.node in named_ids else everything
            if matched > 0 and scale > 0:
                coverage[statement.id] = min(1.0, matched / scale)
        return coverage

    # --- documents ---------------------------------------------------------------

    def _sections(
        self,
        text: str,
        vector: np.ndarray | None,
        candidates: set[str] | None,
        named: list[Node],
        scope: FocusScope,
        expansion: list[str],
        memory: SessionMemory | None,
        limit: int,
    ) -> list[tuple[Section, float]]:
        tuning = self.tuning
        text_hits = self.store.search_documents(query=text, scope=candidates, limit=RANK_DEPTH, expand=expansion)
        vector_hits = [] if vector is None else self.store.search_documents(vector=vector, scope=candidates, limit=RANK_DEPTH)
        if not text_hits and not vector_hits:
            return []
        fused = fuse(text_hits, vector_hits)
        similarity = {hit.id: hit.score for hit in vector_hits}
        words = list(dict.fromkeys(content_tokens(text)))
        linked = {node.id for node in named} | ({scope.focus} if not scope.everything else set())
        ranked: list[tuple[Section, float]] = []
        for section in self.store.get_sections(fused):
            present = set(tokens(f"{section.title} {section.heading} {section.text}"))
            lexical = sum(1 for w in words if w in present) / len(words) if words else 0.0
            relevance = fused[section.id] * tuning.evidence(max(similarity.get(section.id, 0.0), lexical))
            if section.node in linked:
                relevance += tuning.section_link_bonus
            if relevance >= tuning.min_section_relevance:
                ranked.append((section, min(1.0, relevance)))
        ranked.sort(key=lambda item: (-round(item[1], 6), item[0].id))
        chosen: list[tuple[Section, float]] = []
        documents: set[str] = set()
        for section, relevance in ranked:
            if section.document in documents:
                continue  # one section per document: the reader can open the rest
            version = self._version(section.document)
            if memory is not None:
                if (section.id, version) in memory.sections:
                    continue
                memory.sections.add((section.id, version))
            documents.add(section.document)
            chosen.append((section, relevance))
            if len(chosen) == limit:
                break
        return chosen

    def _version(self, key: str) -> int:
        document = self.store.get_document(key)
        return document.version if document else 0

    # --- staleness ---------------------------------------------------------------

    def _updates(self, memory: SessionMemory) -> list[tuple[Statement, Statement | None]]:
        """Statements the session was given that have since been replaced or withdrawn.

        Each change is reported once: the old id is forgotten, the replacement remembered.
        """
        updates: list[tuple[Statement, Statement | None]] = []
        for old in self.store.get_statements(list(memory.statements)):
            if old.active:
                continue
            del memory.statements[old.id]
            replacement = self._current(old)
            if replacement is not None and replacement.id in memory.statements:
                continue  # the session already has the current version
            if old.status == STATUS_MERGED:
                # Merged means "said the same": nothing changed for the reader.
                if replacement is not None:
                    memory.remember(replacement, False)
                continue
            if len(updates) < MAX_UPDATES:
                updates.append((old, replacement))
                if replacement is not None:
                    memory.remember(replacement, False)
        return updates

    def _current(self, statement: Statement) -> Statement | None:
        """Follow ``replaced_by`` to the statement that holds now, if there is one."""
        seen = {statement.id}
        current = statement
        while current.replaced_by is not None and current.replaced_by not in seen:
            seen.add(current.replaced_by)
            following = self.store.get_statement(current.replaced_by)
            if following is None:
                return None
            current = following
            if current.active:
                return current
        return None


def _is_definition(statement: Statement) -> bool:
    return match_key(statement.aspect) == "definition"
