"""What a prompt is about to do - estimated without a model.

A work order ("implement the retry logic") rarely mentions the rules that
apply to it. Knowing the activity lets the read path bring in the rules for
writing code, testing, committing or deploying that hold where the work
happens.

The estimate rests on words alone and is deliberately simple:

* A prompt that opens with an instruction ("add", "fix", "deploy", "schreibe")
  is a work order. If its verb says what kind of work it is, that decides.
* Otherwise the word stems of each activity are counted; the activity with the
  most hits wins, the others count for as much as they keep up.
* An instruction that points at no activity at all is work on code - that is
  what a coding agent is asked to do most of the time.
* Questions keep their activity but with little weight: someone asking "who
  owns the importer?" does not need the coding rules.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .constants import ACTIVITIES, ACTIVITY_GENERAL
from .text import norm

QUESTION_WEIGHT = 0.3
#: What an activity brings along, a little less urgently: writing tests is writing code,
#: and code has to obey the architecture rules that were filed under design.
IMPLIED = {"test": {"code": 0.65}, "code": {"design": 0.7}}
#: ``general`` statements matter to any work, a little less than those of the activity itself.
#: Like the implied shares this is high enough that such a rule still passes the default
#: ``min_relevance`` from the least trusted source at any depth (see ``Tuning.chain_floor``).
GENERAL_SHARE = 0.65
#: A second activity counts only if it has at least this share of the leading one's hits.
_MIN_SHARE = 0.34
_VERB_BONUS = 3

_QUESTION_START = (
    "wie", "was", "wer", "wo", "wann", "warum", "wieso", "welche", "welcher", "welches", "welchen", "womit",
    "wofur", "woran", "wovon", "worum", "wieviel", "gibt es", "ist", "sind", "hat", "haben",
    "how", "what", "who", "where", "when", "why", "which", "whose", "whom", "is", "are", "was", "were",
    "does", "do", "did", "has", "have",
)  # fmt: skip

#: Verbs that open an instruction, with the activity they name (None: any kind of work).
_VERBS: dict[str, str | None] = {
    **dict.fromkeys(
        """implement refactor fix debug optimize optimise rewrite extend improve support handle introduce replace
        simplify integrate expose port upgrade bump rename parse validate cache
        implementiere implementier programmiere refaktoriere behebe korrigiere erweitere verbessere optimiere
        unterstutze ersetze vereinfache integriere""".split(),
        "code",
    ),
    **dict.fromkeys("test teste".split(), "test"),
    **dict.fromkeys(
        "commit merge rebase push tag squash revert committe merge pushe cherry".split(), "versioning"
    ),
    **dict.fromkeys(
        "deploy release ship rollout roll publish deploye rolle veroffentliche release".split(), "operations"
    ),
    **dict.fromkeys(
        """add write build create update change remove delete migrate configure make set setup generate convert
        ensure enable disable move run open cut clean document check review
        fuge schreibe baue erstelle erganze andere lege mache passe entferne losche aktualisiere dokumentiere
        prufe fuhre starte stelle sorge migriere benenne""".split(),
        None,
    ),
}
_POLITE = re.compile(
    r"^(?:(?:bitte|please|kannst du|konntest du|can you|could you|would you|let s|lass uns|pls|hey|ok|okay|"
    r"now|then|next|also|und|and|jetzt|dann|nun)\s+)+"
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
            return GENERAL_SHARE * max(self.weights.values(), default=0.0)
        return self.weights.get(activity, 0.0)

    @property
    def strongest(self) -> str | None:
        return max(self.weights, key=self.weights.get) if self.weights else None


class ActivityEstimator:
    def __init__(self) -> None:
        self._stems = {
            activity: [re.compile(r"(?:^|\s)" + re.escape(norm(stem))) for stem in stems]
            for activity, (_, stems) in ACTIVITIES.items()
            if stems
        }

    def estimate(self, text: str, residual: str | None = None) -> Intent:
        """Estimate the intent of a prompt.

        ``residual`` is the prompt without the node names it mentions: a component
        called "Test Runner" says nothing about the activity.
        """
        flat = norm(text if residual is None else residual)
        if not flat:
            return Intent()
        opening = _POLITE.sub("", flat)
        first = opening.split(" ", 1)[0]
        instruction = first in _VERBS
        question = not instruction and self._is_question(text, norm(text))

        hits = {activity: sum(1 for stem in stems if stem.search(flat)) for activity, stems in self._stems.items()}
        hits = {activity: count for activity, count in hits.items() if count}
        named = _VERBS.get(first) if instruction else None
        if named:
            hits[named] = hits.get(named, 0) + _VERB_BONUS
        if not hits:
            weights = {"code": 1.0} if instruction else {}
        else:
            top = max(hits.values())
            weights = {a: count / top for a, count in hits.items() if count / top >= _MIN_SHARE}
        for activity, implied in IMPLIED.items():
            if weights.get(activity, 0.0) >= 1.0:
                for other, share in implied.items():
                    weights[other] = max(weights.get(other, 0.0), share)
        if question:
            weights = {activity: weight * QUESTION_WEIGHT for activity, weight in weights.items()}
        return Intent(weights=weights, question=question, work_order=bool(weights) and not question)

    @staticmethod
    def _is_question(text: str, flat: str) -> bool:
        if text.rstrip().endswith("?"):
            return True
        first = flat.split(" ", 2)
        return first[0] in _QUESTION_START or " ".join(first[:2]) in _QUESTION_START
