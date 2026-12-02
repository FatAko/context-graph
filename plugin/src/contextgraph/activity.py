"""What a prompt is about to do - estimated without a model.

A work order ("implement the retry logic") rarely mentions the rules that
apply to it. Knowing the activity lets the read path bring in the rules for
writing code, testing, committing or deploying that hold where the work
happens.

The estimate rests on words alone. First it decides what kind of prompt this is:

* Chat - nothing but acknowledgement and steering ("thanks, looks good",
  "go on"). It gets nothing.
* A question about a fact ("who owns the importer?"). Its activity counts with
  little weight: someone asking for an owner does not need the coding rules.
* Everything else is work: instructions, polite requests ("can you ...?"),
  statements of need ("the importer still lacks retries"), fragments ("rate
  limiter for the webhook receiver") and questions about how something is done
  here ("how do I add a dependency?") - their answer depends on the rules too.

People phrase work in more ways than a list of verbs can keep up with. So work
is the default and the exceptions are what gets recognized. The price is known:
an instruction that has nothing to do with the project ("tell me a joke") gets
the rules of the place of work once.

Then the activity:

* The verb that opens an instruction decides, if it names an activity.
* Otherwise the word stems of each activity are counted wherever they stand;
  the activity with the most hits wins, the others count for as much as they
  keep up.
* Work that points at no activity at all is work on code - that is what a
  coding agent is asked to do most of the time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .constants import ACTIVITIES, ACTIVITY_GENERAL, ACTIVITY_WORDS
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

#: Words a prompt can consist of without asking for anything.
_CHAT = frozenset(
    """
    ok okay k yes yeah yep yup no nope nah sure thanks thank you thx ty great good nice cool perfect awesome fine
    alright right correct exactly agreed got it i see understood makes sense sounds looks that this is s all to
    me lgtm go ahead continue proceed please pls then now next so more again carry on keep going hmm hm uh oh ah
    lol haha wow not about maybe wait stop never mind nevermind cancel done finished well much very really too
    and for the a
    idea one works worked
    ja nein jo jep nee doch danke dankeschon dank vielen dir bitte gern gerne super prima toll klasse perfekt
    wunderbar top gut gute idee passt alles klar in ordnung einverstanden genau richtig stimmt verstanden klappt
    weiter mach los leg dann jetzt nochmal noch mal bin mir nicht sicher vielleicht warte stopp halt egal fertig
    schon sehr und das ist
    """.split()
)

_QUESTION_START = (
    "wie", "was", "wer", "wo", "wann", "warum", "wieso", "welche", "welcher", "welches", "welchen", "womit",
    "wofur", "woran", "wovon", "worum", "wieviel", "gibt es", "ist", "sind", "hat", "haben",
    "how", "what", "who", "where", "when", "why", "which", "whose", "whom", "is", "are", "was", "were",
    "does", "do", "did", "has", "have",
)  # fmt: skip

#: As Latin, Chinese and Japanese, and Arabic write it.
_QUESTION_MARKS = ("?", "？", "؟")

#: A question that asks how something is done here, not for a fact.
_HOW_TO = re.compile(
    r"^(?:how (?!many |much |long |old |often |big |far |come )"
    r"|where (?:do|does|should|can|could|would|must|to) "
    r"|what (?:s|is) the (?:\w+ )?(?:process|procedure|way|workflow) "
    r"|wie (?!viele? |lange? |alt |oft |gross |hoch |teuer |schnell |weit |ist |sind |war |waren |heisst |"
    r"heissen |lautet |lauten |steht |stehen |sieht |kommt |kam )"
    r"|wo (?:\w+ ){1,2}(?:ich|wir|man)(?: |$))"
)
#: "How is the migration going?" asks for a state.
_HOW_IS_IT_GOING = re.compile(r"^how (?:is|are|was|were) .*\b(?:going|doing|looking|progressing|coming along)$")
#: A request, whatever the sentence looks like - also when it ends in a question mark.
_REQUEST = re.compile(
    r"(?:^| )(?:"
    r"(?:can|could|would|will) (?:you|we|u)|please|pls|bitte"
    r"|(?:i|we) (?:need|want|d like|would like|should|must|have to)"
    r"|let s|lets|let us|give me|show me|help me|make sure"
    r"|(?:kannst|konntest|wurdest|magst) du|(?:konnen|konnten|sollten|mussen|wollen) wir"
    r"|(?:ich|wir) (?:brauche|brauchen|mochte|mochten|will|wollen)|lass uns|wie ware es"
    r")(?: |$)"
)

#: Verbs that open an instruction, with the activity they name (None: any kind of work).
_VERBS: dict[str, str | None] = {
    **dict.fromkeys(
        """implement refactor fix debug optimize optimise rewrite extend improve support handle introduce replace
        simplify integrate expose port upgrade bump rename parse validate cache install
        implementiere implementier programmiere refaktoriere behebe korrigiere erweitere verbessere optimiere
        unterstutze ersetze vereinfache integriere installiere""".split(),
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
        fuge schreibe schreib baue bau erstelle erstell erganze andere lege leg mache mach passe entferne losche
        aktualisiere dokumentiere prufe fuhre starte stelle sorge migriere benenne""".split(),
        None,
    ),
}
_POLITE = re.compile(
    r"^(?:(?:bitte|please|kannst du|konntest du|can you|could you|would you|let s|lass uns|pls|hey|ok|okay|"
    r"now|then|next|also|und|and|jetzt|dann|nun)\s+)+"
)
#: Words that look like an activity's stem and are not: "funktioniert" is no "Funktion".
_FALSE_FRIENDS = re.compile(r"(?:^|\s)funktionier\w*")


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
        self._signals = {
            activity: [
                *(re.compile(r"(?:^|\s)" + re.escape(norm(stem))) for stem in stems),
                *(re.compile(r"(?:^|\s)" + re.escape(norm(word)) + r"(?:\s|$)") for word in ACTIVITY_WORDS.get(activity, ())),
            ]
            for activity, (_, stems) in ACTIVITIES.items()
            if stems
        }

    def estimate(self, text: str, residual: str | None = None, *, search: bool = False) -> Intent:
        """Estimate the intent of a prompt.

        ``residual`` is the prompt without the node names it mentions: a component
        called "Test Runner" says nothing about the activity. A ``search`` is a
        question, however it is phrased: whoever looks something up is not about
        to do it.
        """
        whole = norm(text)
        if not whole:
            return Intent()
        kind = "question" if search else self._kind(text, whole)
        if kind == "chat":
            return Intent()
        flat = _FALSE_FRIENDS.sub(" ", whole if residual is None else norm(residual))
        hits = {activity: sum(1 for signal in signals if signal.search(flat)) for activity, signals in self._signals.items()}
        hits = {activity: count for activity, count in hits.items() if count}
        first = _POLITE.sub("", flat).split(" ", 1)[0]
        named = _VERBS.get(first)
        if named:
            hits[named] = hits.get(named, 0) + _VERB_BONUS
        if hits:
            top = max(hits.values())
            weights = {a: count / top for a, count in hits.items() if count / top >= _MIN_SHARE}
        else:
            weights = {"code": 1.0} if kind == "work" else {}
        for activity, implied in IMPLIED.items():
            if weights.get(activity, 0.0) >= 1.0:
                for other, share in implied.items():
                    weights[other] = max(weights.get(other, 0.0), share)
        if kind == "question":
            weights = {activity: weight * QUESTION_WEIGHT for activity, weight in weights.items()}
        return Intent(weights=weights, question=kind == "question", work_order=kind == "work")

    def _kind(self, text: str, flat: str) -> str:
        """``chat``, ``question`` (about a fact) or ``work`` - which is everything else."""
        if all(word in _CHAT for word in flat.split()):
            return "chat"
        if _REQUEST.search(flat):
            return "work"
        if _HOW_TO.match(flat) and not _HOW_IS_IT_GOING.match(flat):
            return "work"
        return "question" if self._is_question(text, flat) else "work"

    @staticmethod
    def _is_question(text: str, flat: str) -> bool:
        if text.rstrip().endswith(_QUESTION_MARKS):
            return True
        first = flat.split(" ", 2)
        return first[0] in _QUESTION_START or " ".join(first[:2]) in _QUESTION_START
