"""Finding known nodes in free text - without a model.

Used by the read path on every prompt and by the extraction to tell the model
which nodes exist. A node is mentioned if the text contains its id, an
identifier matching an ``id_pattern``, its name or one of its aliases, on word
boundaries. Longer matches win over shorter ones inside them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import Ontology
from .focus import FocusScope
from .model import Node
from .store import GraphStore
from .text import STOPWORDS, generic_identifiers, match_key, slugify

_RAW_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_MAX_NGRAM = 5
_MAX_TEXT_CHARS = 6000
#: A name carried by more nodes than this says nothing on its own.
_MAX_AMBIGUITY = 3
#: Plural and case endings tolerated at the end of a mention ("Importers", "des Importers"),
#: for names long enough that what remains is still a name and not another word.
_ENDINGS = ("s", "es", "e", "n", "en")
_MIN_STEM = 5


def _stands_out(word: str) -> bool:
    """A very short word is looked up only if its spelling marks it as a name: "UI", not "ui".

    Capitals are the mark where a script has them. A word in a script without upper and
    lower case (张伟) cannot carry it; it is looked up, and has to match a name exactly.
    """
    return word.isupper() or not (word.isascii() or word.lower() != word.upper())


@dataclass(frozen=True, slots=True)
class Mention:
    node: Node
    start: int  # index of the first token
    length: int  # number of tokens
    by_identifier: bool = False


@dataclass(frozen=True, slots=True)
class Recognized:
    mentions: tuple[Mention, ...]
    #: Identifiers in the text (per ``id_pattern`` or ticket-like) that the graph does not know.
    unknown: tuple[str, ...] = ()
    #: The text without the words that name a node.
    residual: str = ""

    @property
    def nodes(self) -> list[Node]:
        """Mentioned nodes in order of first appearance, each once."""
        seen: dict[str, Node] = {}
        for mention in sorted(self.mentions, key=lambda m: m.start):
            seen.setdefault(mention.node.id, mention.node)
        return list(seen.values())


class Recognizer:
    def __init__(self, store: GraphStore, ontology: Ontology):
        self.store = store
        self.ontology = ontology

    def recognize(self, text: str, scope: FocusScope | None = None) -> Recognized:
        text = text[:_MAX_TEXT_CHARS]
        raw = [m.group(0) for m in _RAW_TOKEN.finditer(text)]
        keys = [match_key(token) for token in raw]
        taken = [False] * len(raw)
        mentions: list[Mention] = []

        by_identifier, unknown = self._identifiers(text)
        for node, identifier in by_identifier:
            # Cover the full name if it is written out, so that no part of it matches on its own.
            span = self._span(keys, match_key(node.name).split()) or self._span(keys, match_key(identifier).split())
            if span is not None:
                for index in range(span[0], span[0] + span[1]):
                    taken[index] = True
            start, length = span or (0, 0)
            mentions.append(Mention(node, start, length, by_identifier=True))

        candidates = self._ngram_candidates(raw, keys)
        found = self.store.lookup({key for key, *_ in candidates})
        mentioned_ids = {m.node.id for m in mentions}
        pending: list[tuple[int, int, list[Node]]] = []
        for key, start, length, literal in sorted(candidates, key=lambda c: (-c[2], c[1])):
            nodes = found.get(key)
            if not nodes or any(taken[start : start + length]):
                continue
            nodes = [n for n in nodes if self._plausible(n, key, literal, length)]
            if not nodes:
                continue
            for index in range(start, start + length):
                taken[index] = True
            pending.append((start, length, nodes))
        # Unambiguous names first: they help to settle the ambiguous ones.
        for start, length, nodes in sorted(pending, key=lambda p: len(p[2])):
            for node in self._settle(nodes, scope, mentioned_ids):
                mentions.append(Mention(node, start, length))
                mentioned_ids.add(node.id)
        residual = " ".join(token for token, used in zip(raw, taken, strict=True) if not used)
        return Recognized(tuple(mentions), tuple(unknown), residual)

    # --- identifiers -----------------------------------------------------------

    def _identifiers(self, text: str) -> tuple[list[tuple[Node, str]], list[str]]:
        known: list[tuple[Node, str]] = []
        unknown: list[str] = []
        candidates = dict.fromkeys([*self.ontology.identifiers_in(text), *generic_identifiers(text)])
        for identifier in candidates:
            node = self.store.get_node(slugify(identifier))
            if node is None:
                named = self.store.lookup([match_key(identifier)]).get(match_key(identifier))
                node = named[0] if named and len(named) == 1 else None
                if named and node is None:
                    continue  # ambiguous name; the n-gram pass deals with it
            if node is not None:
                known.append((node, identifier))
            elif self.store.get_document(identifier) is None and not self.store.contains_phrase(identifier):
                unknown.append(identifier)
        return known, unknown

    @staticmethod
    def _span(keys: list[str], wanted: list[str]) -> tuple[int, int] | None:
        if not wanted:
            return None
        for start in range(len(keys) - len(wanted) + 1):
            if keys[start : start + len(wanted)] == wanted:
                return start, len(wanted)
        return None

    # --- names and aliases -----------------------------------------------------

    @staticmethod
    def _ngram_candidates(raw: list[str], keys: list[str]) -> list[tuple[str, int, int, str]]:
        """(lookup key, start, length, literal text) for every word sequence worth looking up."""
        candidates: list[tuple[str, int, int, str]] = []
        for start in range(len(keys)):
            if not keys[start]:
                continue
            for length in range(1, min(_MAX_NGRAM, len(keys) - start) + 1):
                part = keys[start : start + length]
                if not all(part):
                    break
                if length == 1 and (part[0] in STOPWORDS or (len(part[0]) < 3 and not _stands_out(raw[start]))):
                    continue
                literal = " ".join(raw[start : start + length])
                candidates.append((" ".join(part), start, length, literal))
                last = part[-1]
                for ending in _ENDINGS:
                    if last.endswith(ending) and len(last) - len(ending) >= _MIN_STEM:
                        stem = " ".join([*part[:-1], last[: -len(ending)]])
                        candidates.append((stem, start, length, literal))
        return candidates

    def _plausible(self, node: Node, key: str, literal: str, words: int) -> bool:
        """Names that double as ordinary words must be written exactly as the node is called.

        That holds for very short names ("UI" is not "ui") and for one-word names of
        organizing scaffold nodes ("Work", "Team", "Tools"): a prompt saying "it works"
        or "the team" does not name them.
        """
        definition = self.ontology.types.get(node.type)
        organizer = node.scaffold and words == 1 and (definition is None or definition.scaffold_only)
        if len(key) > 3 and not organizer:
            return True
        return any(literal == name for name in (node.name, *node.aliases)) or literal == node.id

    def _settle(self, nodes: list[Node], scope: FocusScope | None, mentioned: set[str]) -> list[Node]:
        """Which of several nodes with the same name are meant."""
        if len(nodes) == 1:
            return nodes
        if scope is not None and not scope.everything:
            inside = [n for n in nodes if n.id in scope]
            if inside:
                nodes = inside
        if len(nodes) > 1 and mentioned:
            below = [n for n in nodes if any(a.id in mentioned for a in self.store.ancestors(n.id))]
            if below:
                nodes = below
        return nodes if len(nodes) <= _MAX_AMBIGUITY else []

    # --- helpers for callers ---------------------------------------------------

    def deepest(self, nodes: list[Node]) -> list[Node]:
        """Drop nodes that are ancestors of other mentioned nodes: the specific one is meant."""
        ancestor_ids = {a.id for node in nodes for a in self.store.ancestors(node.id)}
        return [node for node in nodes if node.id not in ancestor_ids]
