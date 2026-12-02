"""How people really phrase things: does a prompt still get the rules of what it is about to do?

The worlds and the benefit benchmark give their work orders as tidy instructions.
Real prompts are polite requests, questions, statements of need, fragments - in
two languages. This set holds such prompts. A stronger model wrote them in that
style, knowing nothing of the estimator's word lists; they are not prompts that
developers typed. Each is labelled with what it is:

``work``      the developer wants something done or produced in the project
``howto``     asks how to do something here - the answer depends on the project's rules
``fact``      asks for a fact about the project (owner, status, deadline, meaning)
``chat``      acknowledgements and steering ("looks good", "go on")
``offtopic``  general knowledge and tasks that have nothing to do with a project

Measured through the real read path: a small graph holds two project-wide rules
for each activity a prompt can be labelled with, every prompt is read as the
hook reads it, and what counts is which rules arrive. A work or how-to prompt is
right if every rule of its activity arrives. Any other prompt should get no rule
at all; fact questions are counted apart from chat and off-topic prompts,
because a rule can be the answer to a question and is never the answer to "ok".
Beside it stands the older, weaker measure: what the activity estimate says on
its own, with no graph read.

Half of the set is for development. The other half is held out: it is measured
only on request, only as numbers, and every evaluation of it is counted.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from contextgraph import templates
from contextgraph.activity import ActivityEstimator
from contextgraph.config.settings import GlobalConfig
from contextgraph.embedding import Embedder
from contextgraph.llm import Llm, route
from contextgraph.reader import Reader
from contextgraph.service.core import Service
from contextgraph.writer import Proposal

from . import product
from .heldout import Sealed, count_evaluation
from .records import read_json, results_dir
from .stats import proportion

MODEL = "claude-sonnet-5-5"
GRAPH = "phrasing"
NEEDS_RULES = ("work", "howto")
OTHERS = ("fact", "chat", "offtopic")
#: A rule is routed to a prompt from this weight on (see ``Tuning.chain_floor`` and the shares in ``activity``).
ROUTED = 0.65

#: Project-wide rules, two for each activity a prompt of the set can be labelled with:
#: (aspect, value, the sentence as the team said it, activity).
RULES = (
    ("Indentation", "4 spaces", "We indent with 4 spaces.", "code"),
    ("Formatter", "black", "All code is formatted with black.", "code"),
    ("Test Framework", "pytest", "Tests are written with pytest.", "test"),
    ("Test Convention", "one behaviour per test", "Every test checks exactly one behaviour.", "test"),
    ("Commit Format", "Conventional Commits", "Commit messages follow Conventional Commits.", "versioning"),
    ("Branch Scheme", "feature/<ticket> branches off main", "Work happens on feature/<ticket> branches off main.", "versioning"),
    ("Release Process", "every release needs a changelog entry", "Every release needs a changelog entry.", "operations"),
    ("Release Process", "canary for 30 minutes before the full rollout", "A release runs as a canary for 30 minutes before the full rollout.", "operations"),
)
#: What the graph holds besides: facts that no kind of work calls for.
FACTS = (
    ("Purpose", "runs the online shop", "The project runs the online shop.", "general"),
    ("Runtime", "Python 3.13", "The project runs on Python 3.13.", "design"),
    ("Language", "Python", "The project is written in Python.", "design"),
)

SYSTEM = """\
You write realistic prompts that software developers type to an AI coding agent while working inside a project.
Return a JSON list of objects with the fields "text", "kind", "activity" and "language".

"kind" is one of
- "work": the developer wants the agent to do or produce something in the project.
- "howto": the developer asks how to do something in this project; the right answer depends on how this project
  does things.
- "fact": the developer asks for a fact about the project: who owns something, a status, a deadline, what a term
  means, which technology a part uses.
- "chat": acknowledgements, steering and small talk ("looks good", "go on", "hmm, not sure").
- "offtopic": general knowledge questions and tasks that have nothing to do with any software project.

"activity" (for "work" and "howto"; "" otherwise) is what kind of work it is:
- "code": writing or changing source code, including adding dependencies, configuration and scripts.
- "test": writing or running tests.
- "versioning": commits, branches, pull requests, reviews, merges.
- "operations": deploying, releasing, rolling out, monitoring.

Write the prompts the way people really type:
- Vary the phrasing as much as you can: plain imperatives, polite requests, requests phrased as questions,
  statements of need or of a problem ("the importer still lacks retries"), terse fragments, thinking aloud,
  occasional lower case and typos.
- "language": about 60 % "en" and 40 % "de". German prompts use natural German word order, including verbs at
  the end of the sentence and separable verbs.
- Most prompts have 6 to 25 words; some are very short.
- Invent plausible component and feature names. Never mention rules, conventions, style or tooling requirements.
- Do not start more than a third of the "work" prompts with an imperative verb.

Respond ONLY with the JSON list."""

BATCHES = [
    {"work/code": 14, "work/test": 6, "work/versioning": 6, "work/operations": 6, "howto": 10, "fact": 10, "chat": 6, "offtopic": 6},
    {"work/code": 14, "work/test": 6, "work/versioning": 6, "work/operations": 6, "howto": 10, "fact": 10, "chat": 6, "offtopic": 6},
]
KINDS = {"work", "howto", "fact", "chat", "offtopic"}
ACTIVITIES = {"code", "test", "versioning", "operations"}


@dataclass(frozen=True)
class Prompts:
    """The set in its two halves. The held-out half never leaves its seals."""

    dev: list[dict]
    held_out: list[Sealed[dict]]


def generate(llm: Llm) -> list[dict]:
    """Ask the stronger model for the set. Answers are cached, so this is repeatable."""
    environment = route("auto", GlobalConfig()).environment
    prompts: list[dict] = []
    for number, batch in enumerate(BATCHES, 1):
        wanted = ", ".join(f"{count} x {label}" for label, count in batch.items())
        request = f"Batch {number}. Write exactly these prompts, in random order: {wanted}. For \"howto\" spread the activities evenly."
        answer = llm.ask_json(request, system=SYSTEM, model=MODEL, environment=environment)
        for item in answer if isinstance(answer, list) else []:
            if not isinstance(item, dict) or item.get("kind") not in KINDS or not str(item.get("text", "")).strip():
                continue
            activity = item.get("activity") if item.get("activity") in ACTIVITIES else ""
            if item["kind"] in NEEDS_RULES and not activity:
                continue
            prompts.append(
                {"text": item["text"].strip(), "kind": item["kind"], "activity": activity, "language": item.get("language") or "en"}
            )
    for index, prompt in enumerate(prompts):
        prompt["split"] = "dev" if index % 2 == 0 else "test"
    return prompts


def load(path: Path) -> Prompts:
    """The set from its file. What is held out is sealed before anything else can see it."""
    dev: list[dict] = []
    held_out: list[Sealed[dict]] = []
    for prompt in json.loads(path.read_text(encoding="utf-8")):
        if prompt["split"] == "dev":
            dev.append(prompt)
        else:
            held_out.append(Sealed(prompt))
    return Prompts(dev, held_out)


def save(prompts: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(prompts, indent=1, ensure_ascii=False), encoding="utf-8")


# --- the graph the prompts are read on ---------------------------------------------------


@dataclass
class Bench:
    service: Service
    reader: Reader
    #: activity -> ids of the statements that hold its rules
    rules: dict[str, set[int]]

    @property
    def every_rule(self) -> set[int]:
        return set().union(*self.rules.values())

    def close(self) -> None:
        self.service.close()


def build(home: Path, embedder: Embedder | None = None) -> Bench:
    """A graph from the software template that holds the rules and facts above at the project node."""
    os.environ["CG_HOME"] = str(home)
    templates.create_graph(GRAPH, "software")
    service = Service(embedder=embedder, llm=product.llm(), background=False)
    graph = service.graph(GRAPH)
    rules: dict[str, set[int]] = {}
    for kind, statements in (("rule", RULES), ("fact", FACTS)):
        for aspect, value, text, activity in statements:
            proposal = Proposal(aspect=aspect, value=value, text=text, kind=kind, activity=activity)
            written = graph.writer.write(proposal, source="extraction", author="team", focus=graph.default_focus())
            if written.statement is None or not written.statement.active:
                raise RuntimeError(f"the phrasing graph could not be built: {written.summary()}")
            if kind == "rule":
                rules.setdefault(activity, set()).add(written.statement.id)
    return Bench(service, service.reader(graph), rules)


# --- judging one prompt ------------------------------------------------------------------


def read_verdict(prompt: dict, bench: Bench) -> dict:
    """What the read path does with a prompt, read as the hook reads it: in a session of its own, without a focus."""
    reading = bench.reader.read(prompt["text"])
    arrived = {scored.statement.id for scored in reading.statements}
    wanted = bench.rules.get(prompt["activity"], set())
    return {"right": bool(wanted) and wanted <= arrived, "with_rules": bool(arrived & bench.every_rule), "missing": sorted(wanted - arrived)}


def estimate_verdict(prompt: dict, estimator: ActivityEstimator) -> dict:
    """What the activity estimate says on its own: would rules be routed, and those of the labelled activity?"""
    weights = estimator.estimate(prompt["text"]).weights
    return {
        "right": weights.get(prompt["activity"], 0.0) >= ROUTED,
        "with_rules": any(weight >= ROUTED for weight in weights.values()),
        "weights": weights,
    }


def tally(judged: list[tuple[dict, dict]]) -> dict:
    """Counts with their intervals: how many of the prompts that need rules were right, how
    many of the others got rules - per kind, and for chat and off-topic prompts together."""

    def right(*kinds: str, language: str = "") -> dict:
        mine = [verdict for prompt, verdict in judged if prompt["kind"] in kinds and language in ("", prompt["language"])]
        return proportion(sum(verdict["right"] for verdict in mine), len(mine))

    def with_rules(*kinds: str) -> dict:
        mine = [verdict for prompt, verdict in judged if prompt["kind"] in kinds]
        return proportion(sum(verdict["with_rules"] for verdict in mine), len(mine))

    return {
        "needing_rules_right": right(*NEEDS_RULES),
        "work_right": right("work"),
        "howto_right": right("howto"),
        "needing_rules_right_en": right(*NEEDS_RULES, language="en"),
        "needing_rules_right_de": right(*NEEDS_RULES, language="de"),
        **{f"{kind}_with_rules": with_rules(kind) for kind in OTHERS},
        "chat_and_offtopic_with_rules": with_rules("chat", "offtopic"),
        "others_with_rules": with_rules(*OTHERS),
    }


def measure(half: Sequence[dict | Sealed[dict]], bench: Bench) -> dict:
    """One half of the set, by both measures. Returns numbers only - nothing a prompt could be read from."""
    estimator = ActivityEstimator()
    prompts = [item.open() if isinstance(item, Sealed) else item for item in half]
    return {
        "prompts": len(prompts),
        "kinds": dict(sorted(Counter(prompt["kind"] for prompt in prompts).items())),
        "read_path": tally([(prompt, read_verdict(prompt, bench)) for prompt in prompts]),
        "estimate_alone": tally([(prompt, estimate_verdict(prompt, estimator)) for prompt in prompts]),
    }


def recorded_evaluations() -> int:
    """Evaluations of the held-out half that are on record from before they were counted:
    each label of ``results/phrasing.json`` measured both halves."""
    path = results_dir() / "phrasing.json"
    if not path.is_file():
        return 0
    return sum(isinstance(entry, dict) and "test" in entry for entry in read_json(path).values())


def run(prompts: Prompts, home: Path, *, final: bool, name: str, embedder: Embedder | None = None) -> dict:
    """Measure the development half - and the held-out half only if this is a final evaluation."""
    bench = build(home, embedder)
    try:
        result: dict = {
            "what": "prompts written by a model in the style of developer prompts, read through the read path of a graph "
            f"with {len(RULES)} project-wide rules; right = every rule of the labelled activity arrived",
            "dev": measure(prompts.dev, bench),
        }
        if final:
            result["held_out"] = measure(prompts.held_out, bench)
            result["held_out_evaluation"] = count_evaluation("phrasing", name, earlier=recorded_evaluations())
    finally:
        bench.close()
    return result


def failures(prompts: Prompts, home: Path, embedder: Embedder | None = None) -> list[str]:
    """What goes wrong on the development half. There is no such list for the held-out half."""
    bench = build(home, embedder)
    try:
        lines = []
        for prompt in prompts.dev:
            verdict = read_verdict(prompt, bench)
            needs = prompt["kind"] in NEEDS_RULES
            if (needs and not verdict["right"]) or (not needs and verdict["with_rules"]):
                problem = f"misses {len(verdict['missing'])} rule(s)" if needs else "got rules"
                lines.append(f"[{prompt['kind']}/{prompt['activity'] or '-'}/{prompt['language']}] {prompt['text']}  -> {problem}")
    finally:
        bench.close()
    return lines


def show(result: dict) -> None:
    def line(counted: dict) -> str:
        low, high = counted["ci95"]
        share = "n/a" if counted["share"] is None else f"{counted['share']:.1%}"
        return f"{share} ({counted['count']} of {counted['of']}) [{low:.1%} .. {high:.1%}]"

    for half in ("dev", "held_out"):
        if half not in result:
            continue
        measured = result[half]
        counted = f", evaluation number {result['held_out_evaluation']} of this half" if half == "held_out" else ""
        print(f"{half.replace('_', '-')} half: {measured['prompts']} prompts{counted}")
        views = (
            ("read_path", "through the read path", "get every rule of their activity", "get a rule"),
            ("estimate_alone", "the activity estimate alone, no graph read", "have their activity recognized", "are taken for work"),
        )
        for view, title, right, wrong in views:
            row = measured[view]
            print(f"  {title}")
            print(f"    work and how-to prompts that {right}: {line(row['needing_rules_right'])}")
            print(f"      English {line(row['needing_rules_right_en'])}; German {line(row['needing_rules_right_de'])}")
            print(f"    chat and off-topic prompts that {wrong}: {line(row['chat_and_offtopic_with_rules'])}")
            print(f"    questions about facts that {wrong}: {line(row['fact_with_rules'])}")
