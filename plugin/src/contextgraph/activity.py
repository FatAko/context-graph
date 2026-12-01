"""What a prompt is about to do - estimated without a model.

A work order ("implement the retry logic") rarely mentions the rules that
apply to it. Knowing the activity lets the read path bring in the rules for
writing code, testing, committing ... that hold where the work happens.

Two signals, both deterministic:

* word stems per activity ("implement", "refactor", "commit" ...); a hit is decisive;
* otherwise the similarity of the prompt to example work orders per activity.

Questions keep their activity but with little weight: someone asking "who owns
the importer?" does not need the coding rules.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .constants import ACTIVITIES, ACTIVITY_GENERAL
from .embedding import Embedder, EmbeddingUnavailable
from .text import norm

QUESTION_WEIGHT = 0.3
_TEMPERATURE = 0.05
#: Without a stem hit the best example must at least be this similar to count at all.
_MIN_EXAMPLE_SIMILARITY = 0.35

_QUESTION_START = (
    "wie", "was", "wer", "wo", "wann", "warum", "wieso", "welche", "welcher", "welches", "welchen", "womit",
    "wofur", "woran", "wovon", "worum", "wieviel", "gibt es", "ist", "sind", "hat", "haben", "kann", "konnen",
    "how", "what", "who", "where", "when", "why", "which", "whose", "whom", "is", "are", "was", "were",
    "does", "do", "did", "has", "have", "can", "could", "should", "would", "will",
)  # fmt: skip
_IMPERATIVE = re.compile(
    r"^(?:(?:bitte|please|kannst du|konntest du|can you|could you|let s|lass uns)\s+)*"
    r"(setze?|schreibe?|implementiere?|programmiere?|baue?|erstelle?|erganze?|erweitere?|korrigiere?|behebe?|"
    r"andere?|refaktoriere?|fuge?|lege?|mache?|passe?|entferne?|losche?|teste?|committe?|deploye?|rolle?|"
    r"implement|write|build|create|add|extend|fix|update|change|refactor|remove|delete|deploy|migrate|"
    r"configure|test|commit|merge|release|rename|move|make|set up|setup|generate|convert|optimi[sz]e)\b"
)


@dataclass(frozen=True, slots=True)
class Intent:
    """How much each activity applies (0..1), and what kind of prompt this is."""

    weights: dict[str, float] = field(default_factory=dict)
    question: bool = False
    work_order: bool = False

    def weight(self, activity: str) -> float:
        """Weight of a statement's activity; ``general`` statements matter to any work, a little."""
        if activity == ACTIVITY_GENERAL:
            return 0.5 * max(self.weights.values(), default=0.0)
        return self.weights.get(activity, 0.0)

    @property
    def strongest(self) -> str | None:
        return max(self.weights, key=self.weights.get) if self.weights else None


class ActivityEstimator:
    def __init__(self, embedder: Embedder | None = None):
        self.embedder = embedder
        self._examples: dict[str, np.ndarray] | None = None
        self._stems = {
            activity: re.compile(r"(?:^|\s)(?:" + "|".join(re.escape(norm(s)) for s in stems) + ")")
            for activity, (_, stems, _) in ACTIVITIES.items()
            if stems
        }

    def estimate(self, text: str, vector: np.ndarray | None = None) -> Intent:
        """Estimate the intent of a prompt. ``vector`` is its embedding, if already computed."""
        flat = norm(text)
        if not flat:
            return Intent()
        question = self._is_question(text, flat)
        imperative = bool(_IMPERATIVE.match(flat))
        hits = [activity for activity, pattern in self._stems.items() if pattern.search(flat)]
        if hits:
            weights = dict.fromkeys(hits, 1.0)
        else:
            weights = self._by_examples(vector) if (imperative or not question) else {}
        work_order = bool(weights) and (imperative or not question)
        if question and not imperative:
            weights = {activity: weight * QUESTION_WEIGHT for activity, weight in weights.items()}
        return Intent(weights=weights, question=question and not imperative, work_order=work_order)

    @staticmethod
    def _is_question(text: str, flat: str) -> bool:
        if text.rstrip().endswith("?"):
            return True
        first = flat.split(" ", 2)
        return first[0] in _QUESTION_START or " ".join(first[:2]) in _QUESTION_START

    def _by_examples(self, vector: np.ndarray | None) -> dict[str, float]:
        """Soft weights from the similarity to example work orders; empty if nothing is close."""
        if vector is None or self.embedder is None:
            return {}
        examples = self._example_vectors()
        if not examples:
            return {}
        best = {activity: float(np.max(matrix @ vector)) for activity, matrix in examples.items()}
        top = max(best.values())
        if top < _MIN_EXAMPLE_SIMILARITY:
            return {}
        scaled = {activity: np.exp((score - top) / _TEMPERATURE) for activity, score in best.items()}
        return {activity: float(value) for activity, value in scaled.items() if value >= 0.05}

    def _example_vectors(self) -> dict[str, np.ndarray]:
        if self._examples is None:
            try:
                self._examples = {
                    activity: self.embedder.embed(list(examples))
                    for activity, (_, _, examples) in ACTIVITIES.items()
                    if examples
                }
            except EmbeddingUnavailable:
                return {}
        return self._examples
