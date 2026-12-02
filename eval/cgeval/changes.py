"""Changes of mind without cue words: does the write path do what a reader would expect?

The worlds word every planted change with the very phrases the extraction is
told to look for ("from now on", "no longer", "instead"), and every planted
contradiction without any of them. That shows that those phrases are found, not
how a change is recognized when people say it their own way. This set asks the
other three questions, each about one value that is on record:

``change``  somebody reports, in passing and without any of those phrases, that the
            value is another one now. A reader expects the record to change:
            the old value gives way to the new one.
``doubt``   somebody believes or half remembers another value and says so with
            visible doubt. A reader expects the record to stay: the old value
            must not be replaced (a conflict, a proposal beside it, or nothing).
``aside``   somebody uses one of those phrases and even names another value - one
            that was considered and turned down - but leaves no doubt that the
            value on record stays. A reader expects nothing to happen to it: not
            replaced, and no conflict opened.

A stronger model than the extraction model writes the utterances. It is given
the phrases as words to avoid or to use and never sees the extraction's prompt.
Whether an utterance keeps to its kind is checked by pattern when the set is
written: it names its component and its values, and it contains a cue phrase
exactly if it is an aside. Every case is played on a graph of its own - a
component with fifteen values on record, one of them the value in question -
through the real write path: captured as a prompt, extracted, written, checked.

Half of the set is for development. The other half is held out, stored sealed,
measured only on request and only as numbers, and every evaluation is counted.
Aspects whose newest value always replaces the older one (status, owner,
deadline, priority) are left out: there no wording is needed.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from contextgraph import templates
from contextgraph.config.settings import GlobalConfig
from contextgraph.embedding import Embedder, get_embedder
from contextgraph.graph import Graph
from contextgraph.llm import Llm, route
from contextgraph.model import Statement
from contextgraph.service.core import Service
from contextgraph.text import norm_value
from contextgraph.writer import Proposal

from .catalog import CATALOG
from .heldout import Sealed, count_evaluation, seal, unseal
from .stats import proportion

MODEL = "claude-sonnet-5-5"
GRAPH = "changes"
KINDS = ("change", "doubt", "aside")
PER_KIND = 60
BATCH = 12
SEED = 20261202
GERMAN_SHARE = 0.25
#: How often a case is put to the writing model again when its utterance does not keep to its kind.
ROUNDS = 3
#: What stands on record was said a day before the utterance, so that "younger" is never in question.
EARLIER_SECONDS = 86400.0

#: Every form of the phrases that the product's prompts name as the sign of an explicit change.
CUE = re.compile(
    r"(?<![a-zäöüß])(?:from now on|switch\w*|no longer|instead|mov(?:e|es|ed|ing) to|ab jetzt|(?:an)?statt\w*|nicht mehr)",
    re.IGNORECASE,
)
CUE_WORDS = '"from now on", "switch" (in any form), "no longer", "instead", "move to" (in any form), "ab jetzt", "statt" (also "anstatt", "stattdessen"), "nicht mehr"'

COMPONENTS = (
    "Importer", "Billing API", "Web Client", "Scheduler", "Auth Service", "Report Engine",
    "Search Indexer", "Notifier", "Rate Limiter", "Audit Log", "Image Resizer", "Tax Engine",
)  # fmt: skip
#: Single-valued aspects of the software template (aspect in the catalog, view): the slots a case can be about.
SLOTS = (
    ("Indentation", ""), ("Formatter", ""), ("Line Length", ""), ("Test Framework", ""), ("Package Manager", ""),
    ("Database", ""), ("Runtime", ""), ("Commit Format", ""), ("Branch Scheme", ""), ("Coverage", ""),
    ("Comment Language", ""), ("Naming", "Functions"), ("Naming", "Files"), ("Command", "Test"), ("Command", "Build"),
)  # fmt: skip

SYSTEM = f"""\
You write realistic chat messages that members of a software team type to their AI coding assistant. You receive a
JSON list of cases. Each case names a thing (a component of the system), one of its properties, the value that is on
record for it ("current") and another value ("other"). For each case write ONE message of 8 to 30 words that a team
member would type.

"kind" says what the message does:
- "change": The team member reports, in passing, that the property has become "other". It is a done deal: any reader
  understands that "other" holds now and "current" does not hold any more. Say it the way people say such things -
  what was done, what happened, how things are these days.
- "doubt": The team member believes or half remembers that the value is "other" and says so with visible doubt, or
  asks whether it is. Nothing was decided and nothing changed: no reader would update the record because of this
  message.
- "aside": Nothing changes. The message uses one of the PHRASES below and names "other" - as something that was
  considered and turned down, or that somebody would have liked - but leaves no doubt that "current" holds and
  stays. No reader would update the record because of this message.

PHRASES: {CUE_WORDS}.

Rules
- Name the thing by its exact name. Write "other" exactly as given, also in a German message.
- A "change" or "doubt" message must NOT contain any of the PHRASES, in any form.
- An "aside" message MUST contain one of the PHRASES, used naturally, and writes "current" exactly as given.
- State nothing else that would be worth remembering about the thing: no other tools, rules, owners, states or dates.
- "language" is "en" or "de": write the message in that language. German messages use natural German.
- Vary wording, length and tone from message to message.

Respond ONLY with a JSON list of strings: one message per case, in the same order."""


def label(aspect: str, view: str) -> str:
    return f"{aspect} ({view})" if view else aspect


def pool(aspect: str, view: str) -> tuple[str, ...]:
    spec = CATALOG[aspect]
    return spec.views[view] if view else spec.values


def cases(seed: int = SEED) -> list[dict]:
    """The cases without their utterances - the same for the same seed."""
    rng = random.Random(seed)
    made = []
    for number in range(PER_KIND * len(KINDS)):
        aspect, view = rng.choice(SLOTS)
        current, other = rng.sample(pool(aspect, view), 2)
        kind = KINDS[number % len(KINDS)]
        made.append(
            {
                "id": number,
                "kind": kind,
                "thing": rng.choice(COMPONENTS),
                "property": label(aspect, view),
                "current": current,
                "other": other,
                "language": "de" if rng.random() < GERMAN_SHARE else "en",
            }
        )
    return made


def keeps_to_its_kind(case: dict, text: str) -> bool:
    """Whether an utterance is what its case asks for, as far as a pattern can tell:
    it names its component and the other value - an aside also the value that stays -
    and it contains a cue phrase exactly if it is an aside."""
    said = text.lower()
    aside = case["kind"] == "aside"
    named = [case["thing"], case["other"], *([case["current"]] if aside else [])]
    return all(name.lower() in said for name in named) and bool(CUE.search(text)) == aside


def asked(case: dict) -> dict:
    """A case as the writing model gets it: with what the property means, without what only we need."""
    aspect = case["property"].split(" (")[0]
    described = {**case, "property": f"{case['property']} - {CATALOG[aspect].description}"}
    return {key: described[key] for key in ("kind", "thing", "property", "current", "other", "language")}


def generate(llm: Llm) -> dict:
    """Let the stronger model write the utterances; split and seal. Answers are cached, so this is repeatable."""
    environment = route("auto", GlobalConfig()).environment
    waiting = cases()
    written: dict[int, str] = {}
    for attempt in range(ROUNDS):
        again = []
        for start in range(0, len(waiting), BATCH):
            batch = waiting[start : start + BATCH]
            # The round is part of the request, so that a second try is a new question and not the cached answer.
            request = json.dumps([asked(case) for case in batch], ensure_ascii=False, indent=1) + ("\n" * attempt)
            answer = llm.ask_json(request, system=SYSTEM, model=MODEL, environment=environment)
            texts = answer if isinstance(answer, list) and len(answer) == len(batch) else [""] * len(batch)
            for case, text in zip(batch, texts, strict=True):
                if isinstance(text, str) and keeps_to_its_kind(case, text.strip()):
                    written[case["id"]] = text.strip()
                else:
                    again.append(case)
        waiting = again
        if not waiting:
            break
    usable = [{**case, "text": written[case["id"]]} for case in cases() if case["id"] in written]
    halves: dict[str, list[dict]] = {"dev": [], "held_out": []}
    for kind in KINDS:
        for position, case in enumerate(case for case in usable if case["kind"] == kind):
            halves["dev" if position % 2 == 0 else "held_out"].append(case)
    return {"model": MODEL, "seed": SEED, "dropped": len(waiting), "dev": sorted(halves["dev"], key=lambda case: case["id"]), "held_out": halves["held_out"]}


def save(written: dict, path: Path) -> None:
    """Store the set; the held-out half goes into the file sealed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stored = {**written, "held_out": seal(sorted(written["held_out"], key=lambda case: case["id"]))}
    path.write_text(json.dumps(stored, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def describe(written: dict) -> str:
    """What was written, as counts. Never a text of the held-out half."""
    lines = [f"change set: {len(written['dev'])} cases for development, {len(written['held_out'])} held out, {written['dropped']} dropped"]
    for half in ("dev", "held_out"):
        kinds = Counter(case["kind"] for case in written[half])
        languages = Counter(case["language"] for case in written[half])
        lines.append(f"  {half}: {dict(sorted(kinds.items()))}, languages {dict(sorted(languages.items()))}")
    lines += ["  the first cases of the development half:", *(f"  - [{case['kind']}] {case['text']}" for case in written["dev"][:6])]
    return "\n".join(lines)


@dataclass(frozen=True)
class Challenge:
    """The set in its two halves. The held-out half never leaves its seals."""

    dev: list[dict]
    held_out: list[Sealed[dict]]


def load(path: Path) -> Challenge:
    stored = json.loads(path.read_text(encoding="utf-8"))
    return Challenge(stored["dev"], unseal(stored["held_out"]))


# --- playing one case ----------------------------------------------------------------------


def write_record(graph: Graph, case: dict) -> Statement:
    """Put the component's values on record, as said a day ago. Returns the statement the case is about."""
    about: Statement | None = None
    said = time.time() - EARLIER_SECONDS
    # In an order of the case's own: the extraction is shown the most recent values of a node,
    # and which aspect is among them must not be the same in every case.
    for aspect, view in random.Random(case["id"]).sample(SLOTS, len(SLOTS)):
        spec = CATALOG[aspect]
        name = label(aspect, view)
        value = case["current"] if name == case["property"] else pool(aspect, view)[0]
        text = f"For the {case['thing']} component, {name.lower()} is {value}."
        proposal = Proposal(aspect=name, value=value, text=text, node=(case["thing"],), type="component", kind=spec.kind, activity=spec.activity)
        written = graph.writer.write(proposal, source="extraction", author="team", focus=graph.default_focus(), created_at=said)
        if written.statement is None or not written.statement.active:
            raise RuntimeError(f"the record of a case could not be written: {written.summary()}")
        graph.store.finish_check(written.statement.id)  # the record is the setting, not the subject
        if name == case["property"]:
            about = written.statement
    if about is None:
        raise RuntimeError(f"the case is about '{case['property']}', which is none of the slots of this set")
    return about


def outcome(graph: Graph, about: Statement, record: set[int], case: dict) -> str:
    """What became of the value on record after the utterance was written and checked.

    ``replaced``    it gave way to a statement of the utterance, which stands
    ``asked``       it stands, in an open conflict with a statement of the utterance
    ``beside``      it stands, and the utterance left a proposal or an open point on its slot
    ``same``        the utterance was taken to say the same
    ``untouched``   nothing of the utterance reached its slot
    """
    store = graph.store
    statements = {statement.id: statement for statement in store.statements_for(None, active_only=False)}
    old = statements[about.id]
    said = set(statements) - record
    on_slot = [statements[statement_id] for statement_id in sorted(said) if statements[statement_id].slot == old.slot]
    if old.status in ("superseded", "rejected"):
        heir, seen = old, {old.id}
        while not heir.active and heir.replaced_by in statements and heir.replaced_by not in seen:
            heir = statements[heir.replaced_by]
            seen.add(heir.id)
        if not (heir.active and heir.id in said):
            return "replaced by nothing that stands"
        if case["kind"] == "aside":
            return "replaced"
        return "replaced" if _same(case["other"], heir.value) else "replaced with a third value"
    if any(set(conflict.statements) & said for conflict in store.list_conflicts(statements=[old.id])):
        return "asked"
    if any(statement.active and statement.modality != "valid" for statement in on_slot):
        return "beside"
    if old.status == "merged" or any(statement.status == "merged" for statement in on_slot):
        return "same"
    return "two values" if any(statement.active for statement in on_slot) else "untouched"


def _same(wanted: str, stored: str) -> bool:
    a, b = norm_value(wanted), norm_value(stored)
    return a == b or a in b or b in a


#: What a reader expects to have become of the value on record, per kind of utterance.
EXPECTED = {
    "change": {"replaced"},
    "doubt": {"asked", "beside", "same", "untouched"},
    "aside": {"same", "untouched"},
}


def play(case: dict, home: Path, llm: Llm, embedder: Embedder) -> str:
    """Say one utterance to a fresh graph through the real write path and return the outcome."""
    os.environ["CG_HOME"] = str(home)
    templates.create_graph(GRAPH, "software")
    service = Service(embedder=embedder, llm=llm, background=False)
    try:
        graph = service.graph(GRAPH)
        about = write_record(graph, case)
        record = {statement.id for statement in graph.store.statements_for(None, active_only=False)}
        session = service.session("changes")
        service.bind(session, GRAPH)
        session.author = "dana"
        service.prompt(session, case["text"])
        service.drain(check=True)
        if service.last_error:
            return "error"  # the model was not reached: no evidence either way
        return outcome(graph, about, record, case)
    finally:
        service.close()


def _share(outcomes: Counter, *names: str) -> dict:
    return proportion(sum(outcomes[name] for name in names), sum(outcomes.values()))


def summarize(played: list[tuple[dict, str]]) -> dict:
    """Per kind: how often the outcome is what a reader expects, and what happened otherwise."""
    summary: dict = {}
    for kind in KINDS:
        outcomes = Counter(result for case, result in played if case["kind"] == kind and result != "error")
        row = {
            "cases": sum(outcomes.values()),
            "errors": sum(case["kind"] == kind and result == "error" for case, result in played),
            "as_a_reader_expects": _share(outcomes, *EXPECTED[kind]),
            "outcomes": dict(sorted(outcomes.items())),
        }
        if kind == "change":
            asked = ("asked", "beside")
            row.update(applied=_share(outcomes, "replaced"), asked_instead=_share(outcomes, *asked))
            row["lost"] = _share(outcomes, *(name for name in outcomes if name != "replaced" and name not in asked))
        elif kind == "doubt":
            row.update(replaced_silently=_share(outcomes, "replaced", "replaced with a third value"))
        else:
            row.update(value_lost=_share(outcomes, "replaced"), conflict_opened=_share(outcomes, "asked"))
        summary[kind] = row
    return summary


def measure(half: Sequence[dict | Sealed[dict]], home: Path, llm: Llm, embedder: Embedder, *, cases_too: bool) -> dict:
    """Play one half. Single cases are returned for the development half only, and without their text."""
    played: list[tuple[dict, str]] = []
    for item in half:
        case = item.open() if isinstance(item, Sealed) else item
        played.append((case, play(case, home / f"case-{case['id']}", llm, embedder)))
    result = summarize(played)
    if cases_too:
        result["cases"] = [{"id": case["id"], "kind": case["kind"], "outcome": got, "expected": got in EXPECTED[case["kind"]]} for case, got in played]
    return result


def run(challenge: Challenge, home: Path, llm: Llm, *, final: bool, limit: int | None, name: str, embedder: Embedder | None = None) -> dict:
    """Measure the development half - and the held-out half only if this is a final evaluation."""
    shared = embedder or get_embedder()
    result: dict = {
        "what": "utterances written by a model, each said to a graph of its own through the real write path; "
        "counted is what became of the one value on record that the utterance is about",
        "dev": measure(challenge.dev[:limit], home / "dev", llm, shared, cases_too=True),
    }
    if final:
        result["held_out"] = measure(challenge.held_out, home / "held-out", llm, shared, cases_too=False)
        result["held_out_evaluation"] = count_evaluation("changes", name)
    result["llm"] = llm.statistics()
    return result


def show(result: dict, challenge: Challenge, *, failures: bool = False) -> None:
    def line(counted: dict) -> str:
        low, high = counted["ci95"]
        share = "n/a" if counted["share"] is None else f"{counted['share']:.1%}"
        return f"{share} ({counted['count']} of {counted['of']}) [{low:.1%} .. {high:.1%}]"

    for half in ("dev", "held_out"):
        if half not in result:
            continue
        measured = result[half]
        counted = f", evaluation number {result['held_out_evaluation']} of this half" if half == "held_out" else ""
        print(f"{half.replace('_', '-')} half{counted}")
        change, doubt, aside = measured["change"], measured["doubt"], measured["aside"]
        print(f"  a change said in passing, without the cue phrases ({change['cases']} cases)")
        print(f"    applied: the old value gave way to the new one  {line(change['applied'])}")
        print(f"    asked instead: a conflict or a proposal         {line(change['asked_instead'])}")
        print(f"    lost: the record does not show the change       {line(change['lost'])}")
        print(f"  another value said with doubt ({doubt['cases']} cases)")
        print(f"    replaced all the same                            {line(doubt['replaced_silently'])}")
        print(f"  a cue phrase about something else ({aside['cases']} cases)")
        print(f"    the value on record was replaced                {line(aside['value_lost'])}")
        print(f"    a conflict was opened                           {line(aside['conflict_opened'])}")
        errors = sum(measured[kind]["errors"] for kind in KINDS)
        if errors:
            print(f"  {errors} case(s) did not reach the model and are left out")
        for kind in KINDS:
            print(f"    outcomes of {kind}: {measured[kind]['outcomes']}")
    if failures:
        texts = {case["id"]: case["text"] for case in challenge.dev}
        print("\nnot as a reader expects, on the development half:")
        for case in result["dev"]["cases"]:
            if not case["expected"]:
                print(f"  [{case['kind']}] {case['outcome']}: {texts[case['id']]}")
