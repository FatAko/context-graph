"""How people really phrase things: does the read path still see what a prompt is about to do?

The worlds and the benefit benchmark give their work orders as tidy instructions.
Real prompts are polite requests, questions, statements of need, fragments - in
two languages. This set holds such prompts, written by a stronger model that
knows nothing of the estimator's word lists, labelled with what they are:

``work``      the developer wants something done or produced in the project
``howto``     asks how to do something here - the answer depends on the project's rules
``fact``      asks for a fact about the project (owner, status, deadline, meaning)
``chat``      acknowledgements and steering ("looks good", "go on")
``offtopic``  general knowledge and tasks that have nothing to do with a project

Half of the set is for development, the other half is held out: it is only
ever looked at as a number.
"""

from __future__ import annotations

import json
from pathlib import Path

from contextgraph.activity import ActivityEstimator
from contextgraph.config.settings import GlobalConfig
from contextgraph.llm import Llm, route

MODEL = "claude-sonnet-5-5"
NEEDS_RULES = ("work", "howto")
#: A rule is routed to a prompt from this weight on (see ``Tuning.chain_floor`` and the shares in ``activity``).
ROUTED = 0.65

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


def judge(prompt: dict, estimator: ActivityEstimator) -> dict:
    intent = estimator.estimate(prompt["text"])
    routes_rules = any(weight >= ROUTED for weight in intent.weights.values())
    if prompt["kind"] in NEEDS_RULES:
        right = intent.weights.get(prompt["activity"], 0.0) >= ROUTED
    else:
        right = not routes_rules
    return {"routes_rules": routes_rules, "right": right, "weights": intent.weights, "question": intent.question}


def measure(prompts: list[dict], split: str) -> dict:
    """Share of prompts handled right, per kind: rules of the right activity for work and how-to
    prompts, no rule routing for the others."""
    estimator = ActivityEstimator()
    rows = [(prompt, judge(prompt, estimator)) for prompt in prompts if prompt["split"] == split]
    result: dict = {"prompts": len(rows)}
    for kind in ("work", "howto", "fact", "chat", "offtopic"):
        mine = [verdict for prompt, verdict in rows if prompt["kind"] == kind]
        result[kind] = {"prompts": len(mine), "right": sum(v["right"] for v in mine) / len(mine) if mine else 0.0}
    needing = [verdict for prompt, verdict in rows if prompt["kind"] in NEEDS_RULES]
    others = [verdict for prompt, verdict in rows if prompt["kind"] not in NEEDS_RULES]
    result["rules_where_needed"] = sum(v["right"] for v in needing) / len(needing) if needing else 0.0
    result["recognized_as_work"] = sum(v["routes_rules"] for v in needing) / len(needing) if needing else 0.0
    result["rules_where_not_needed"] = sum(v["routes_rules"] for v in others) / len(others) if others else 0.0
    for language in ("en", "de"):
        mine = [verdict for prompt, verdict in rows if prompt["kind"] in NEEDS_RULES and prompt["language"] == language]
        result[f"rules_where_needed_{language}"] = sum(v["right"] for v in mine) / len(mine) if mine else 0.0
    return result


def failures(prompts: list[dict], split: str = "dev") -> list[str]:
    """What goes wrong on the development half - the held-out half is never listed."""
    if split != "dev":
        raise ValueError("only the development half may be looked at")
    estimator = ActivityEstimator()
    lines = []
    for prompt in prompts:
        if prompt["split"] != "dev":
            continue
        verdict = judge(prompt, estimator)
        if not verdict["right"]:
            lines.append(f"[{prompt['kind']}/{prompt['activity'] or '-'}/{prompt['language']}] {prompt['text']}  -> {verdict['weights']}")
    return lines


def load(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def save(prompts: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(prompts, indent=1, ensure_ascii=False), encoding="utf-8")
