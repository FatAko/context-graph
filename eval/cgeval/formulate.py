"""Turning structured truth into the way people actually say things.

A stronger model than the extraction model writes the utterances, questions
and work orders, so that the extraction never gets to recognize its own
wording. Results are stored with the world; a formulated world is data and
is committed, which makes every later run repeatable without this step.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

from contextgraph.config.settings import GlobalConfig
from contextgraph.llm import Llm, route

from .catalog import ROOT, THEMES
from .world import World, aspect_spec

FORMULATION_MODEL = "claude-sonnet-5-5"
BATCH = 10

STATEMENTS = """\
You write realistic chat messages of a software team. You receive a JSON list of facts. For each fact write ONE
message that a team member would type to an AI coding assistant or into the team chat and that states this fact:
natural, colloquial, sometimes wrapped in a short remark, but unambiguous.

Rules
- Keep the exact names of things (people, components, identifiers) and the exact value. Invent no other durable
  facts, names or numbers.
- Do not parrot the property label if natural wording exists ("we indent with tabs", not "Indentation: tabs"),
  but which property is meant must be clear from the message alone.
- "place" says how to refer to the thing:
    "named"      mention it by its name (including its identifier if it has one).
    "introduce"  mention it by name, say what kind of thing it is, and say what it belongs to ("belongs_to").
    "orphan"     mention it by name and say what kind of thing it is, but do NOT say what it belongs to.
    "implicit"   do NOT mention the thing at all: the speaker is working inside it ("here", "in this one", or nothing).
- "mode" says how the fact relates to what was said before:
    "state"     a plain statement.
    "repeat"    the same fact as an earlier message, in clearly different words.
    "change"    the value given as "previous" no longer holds. Use explicit change wording
                ("from now on", "we're switching to", "no longer", "instead of").
    "conflict"  state the value plainly as a fact, WITHOUT any change wording and without mentioning another value.
- If a fact has "must_say", the message has to say that explicitly.
- Write about one message in five in German, the others in English. Vary length (8 to 30 words) and tone.

Respond ONLY with a JSON list of strings: one message per fact, in the same order."""

QUESTIONS = """\
You write questions of a software team. You receive a JSON list of facts. For each fact write ONE question that
a team member would ask an assistant and whose answer is exactly the given value.

Rules
- Name the thing the question is about by its name or identifier.
- Do NOT put the value, or obvious parts of it, into the question.
- Natural wording; do not parrot the property label if a natural phrasing exists.
- About one question in five in German, the others in English.

Respond ONLY with a JSON list of strings: one question per fact, in the same order."""

WORK_ORDERS = """\
You write task instructions that a developer gives to an AI coding agent. You receive a JSON list of tasks. For
each task write ONE instruction of 10 to 25 words.

Rules
- "activity" says what kind of work it is:
    "code"        implement, extend, refactor or fix something plausible for this unit.
    "test"        write or extend automated tests for something in this unit.
    "versioning"  commit the current changes, create a branch or open a pull request.
    "operations"  deploy, release or roll out the unit.
- If "name_unit" is true, mention the unit by its name. If it is false, do NOT mention it: the agent is already
  working inside it.
- Say WHAT to do, never HOW: mention no rules, conventions, tools, libraries, style or format requirements.
- About one instruction in five in German, the others in English.

Respond ONLY with a JSON list of strings: one instruction per task, in the same order."""


def _kind_of(world: World, key: str) -> str:
    return world.nodes[key].type


def statement_records(world: World) -> list[dict]:
    theme = THEMES[world.theme]
    records = []
    for statement in world.statements:
        node = world.nodes[statement.node]
        spec = aspect_spec(world, statement.aspect)
        if statement.implicit:
            place = "implicit"
        elif statement.introduce and node.orphan:
            place = "orphan"
        elif statement.introduce:
            place = "introduce"
        else:
            place = "named"
        record = {
            "thing": node.name,
            "kind_of_thing": node.type,
            "property": f"{statement.aspect} - {spec.description}",
            "value": statement.value,
            "nature": statement.kind,
            "place": place,
            "mode": {"base": "state", "duplicate": "repeat", "supersede": "change", "contradict": "conflict"}[statement.role],
        }
        if statement.aspect.startswith("Status ("):
            view = statement.aspect.split("(")[1].rstrip(")")
            record["must_say"] = f"that this is the status in the '{view}' view (e.g. 'on the {view.lower()}', 'in the {view.lower()}')"
        if node.role == ROOT:
            record["thing"] = f"{node.name} (the whole {node.type}; 'we', 'everywhere', 'across {theme.project_aliases[0]}')"
        if place == "introduce" and node.parent and world.nodes[node.parent].role != ROOT:
            parent = world.nodes[node.parent]
            record["belongs_to"] = f"{parent.type} {parent.name}"
        if statement.role == "supersede" and statement.ref is not None:
            record["previous"] = world.statement(statement.ref).value
        records.append(record)
    return records


def question_records(world: World) -> list[dict]:
    records = []
    for question in world.questions:
        statement = world.statement(question.statement)
        node = world.nodes[statement.node]
        spec = aspect_spec(world, statement.aspect)
        records.append(
            {"thing": node.name, "kind_of_thing": node.type, "property": f"{statement.aspect} - {spec.description}", "value": statement.value}
        )
    return records


def work_order_records(world: World) -> list[dict]:
    purposes = {s.node: s.value for s in world.statements if s.aspect == "Purpose" and s.role == "base"}
    return [
        {
            "unit": world.nodes[order.unit].name,
            "what_the_unit_does": purposes.get(order.unit, ""),
            "activity": order.activity,
            "name_unit": not order.with_focus,
        }
        for order in world.work_orders
    ]


def _batches(llm: Llm, system: str, records: list[dict], workers: int = 4) -> list[str]:
    environment = route("auto", GlobalConfig()).environment

    def one(batch: list[dict]) -> list[str]:
        prompt = json.dumps(batch, ensure_ascii=False, indent=1)
        for attempt in range(3):
            answer = llm.ask_json(prompt + ("\n" * attempt), system=system, model=FORMULATION_MODEL, environment=environment)
            if isinstance(answer, list) and len(answer) == len(batch) and all(isinstance(a, str) and a.strip() for a in answer):
                return [a.strip() for a in answer]
        raise RuntimeError(f"the formulation model did not return {len(batch)} strings")

    batches = [records[start : start + BATCH] for start in range(0, len(records), BATCH)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [text for texts in pool.map(one, batches) for text in texts]


def formulate(world: World, llm: Llm) -> World:
    """Fill in utterances, question texts and work order texts. Idempotent thanks to the model cache."""
    for statement, text in zip(world.statements, _batches(llm, STATEMENTS, statement_records(world)), strict=True):
        statement.utterance = text
    for question, text in zip(world.questions, _batches(llm, QUESTIONS, question_records(world)), strict=True):
        question.text = text
    for order, text in zip(world.work_orders, _batches(llm, WORK_ORDERS, work_order_records(world)), strict=True):
        order.text = text
    return world
