"""The acceptance measures of the specification, computed on a built graph.

=====================================================  ===========
measure                                                 target
=====================================================  ===========
placement: right parent                                 >= 95 %
slot assignment (pairwise F1 on node and aspect)        >= 0.90
conflicts and supersessions detected                    >= 90 % at <= 5 % false alarms
expected statement injected for direct questions        >= 95 %
expected rules injected for work orders in focus        >= 90 %
read latency p95 (at 10,000 statements: scale test)     <= 50 ms
injected characters per prompt, median                  <= 3,000
=====================================================  ===========

Three of them exist in two definitions. The first is the one the acceptance run
was recorded with and keeps its name; the second is stricter, was added after a
review of the first and carries ``_strict`` (placement: ``_of_all``):

placement     over the nodes that were created | over the nodes the truth expects
detected      a supersession if the old statement is superseded and the new one active;
              a contradiction if the two ever shared a conflict
              | a supersession only if the old statement gave way to the new one (at once
              or through statements in between); a contradiction only if their conflict
              still asks a person, or a person decided it
false alarms  flagged pairs the truth does not pair at all
              | and pairs it does pair that carry a flag of the wrong kind: a duplicate
              in a conflict or replaced, a contradiction applied as a replacement, an
              explicit change left as a conflict

Every proportion is also reported with its count, its denominator and a 95 %
interval, under ``proportions``. The latency is the time inside ``Reader.read``
on the open graph - not the formatting, not HTTP, not the hook process a prompt
really waits for (the scale test measures those).
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass
from itertools import combinations

from contextgraph.formatting import format_reading
from contextgraph.model import Statement
from contextgraph.reader import Reader, Tuning
from contextgraph.store import GraphStore
from contextgraph.text import norm, norm_value

from . import product
from .catalog import ROOT, THEMES
from .checks import invariants
from .pipeline import Run
from .stats import bootstrap, percentile, proportion
from .world import TruthStatement

TARGETS = {
    "placement": 0.95,
    "slot_f1": 0.90,
    "findings_detected": 0.90,
    "false_alarms": 0.05,
    "questions": 0.95,
    "work_orders": 0.90,
    "latency_p95_ms": 50.0,
    "chars_median": 3000,
}
#: Lists of single cases in a result are for looking at, not for counting.
_LISTED = 20
_REPLACED = ("superseded", "rejected")
#: Seed of the interval over work orders, so that a result can be recomputed exactly.
_BOOTSTRAP_SEED = 3


# --- mapping truth to what the system stored ---------------------------------------------


def _best(truth: TruthStatement, candidates: list[Statement]) -> Statement | None:
    """Of the statements an utterance produced, the one that carries the truth's fact."""
    if not candidates:
        return None
    value = norm_value(truth.value)
    name = norm(truth.aspect.split(" (")[0])

    def score(statement: Statement) -> tuple[int, int, int]:
        stored = norm_value(statement.value)
        same_value = stored == value or (value and (value in stored or stored in value))
        return (int(bool(same_value)), int(norm(statement.aspect) == name), -statement.id)

    return max(candidates, key=score)


def mapping(run: Run) -> dict[int, Statement | None]:
    """truth statement id -> the stored statement that stands for it (or None)."""
    store = run.graph.store
    return {
        truth.id: _best(truth, store.get_statements(run.produced.get(truth.id, [])))
        for truth in run.world.statements
    }


# --- writing -------------------------------------------------------------------------------


def placement(run: Run) -> dict:
    """Does every node hang where the truth says - including the unassigned mark of orphans?"""
    world, store = run.world, run.graph.store
    theme = THEMES[world.theme]
    area = {role: ids[0] for role, ids in theme.areas.items()}
    area.setdefault("work2", area["work1"])
    area.setdefault("work3", area["work1"])
    correct = created = 0
    wrong: list[str] = []
    for truth in world.nodes.values():
        if truth.role == ROOT:
            continue
        node_id = run.node_id(truth.key)
        node = store.get_node(node_id) if node_id else None
        if node is None:
            wrong.append(f"{truth.name}: not created")
            continue
        created += 1
        above = truth.parent
        expected = area[truth.role] if above is None or world.nodes[above].role == ROOT else run.node_id(above)
        if node.parent == expected and node.unassigned == truth.orphan and node.type == truth.type:
            correct += 1
        else:
            flag = " unassigned" if node.unassigned else ""
            wrong.append(f"{truth.name}: {node.type} below {node.parent}{flag}, expected {truth.type} below {expected}")
    total = len(world.nodes) - 1
    known = {run.node_id(key) for key in world.nodes}
    spurious = [n.name for n in store.nodes(scaffold=False) if n.id not in known]
    return {
        "placement": correct / created if created else 0.0,
        "placement_of_all": correct / total if total else 0.0,
        "nodes_expected": total,
        "nodes_created": created,
        "nodes_correct": correct,
        "nodes_spurious": len(spurious),
        "spurious": spurious[:_LISTED],
        "wrong": wrong[:_LISTED],
        "proportions": {"placement": proportion(correct, created), "placement_of_all": proportion(correct, total)},
    }


def slots(run: Run, mapped: dict[int, Statement | None]) -> dict:
    """Pairwise F1: do two statements share a slot in the graph exactly when they do in truth?"""
    world = run.world
    system = {truth_id: stored.slot if stored is not None else None for truth_id, stored in mapped.items()}
    tp = fp = fn = 0
    for a, b in combinations(world.statements, 2):
        same_truth = a.slot == b.slot
        same_system = system[a.id] is not None and system[a.id] == system[b.id]
        tp += same_truth and same_system
        fp += same_system and not same_truth
        fn += same_truth and not same_system
    stored = [(truth, found) for truth in world.statements if (found := mapped[truth.id]) is not None]
    node_ok = sum(found.node == run.node_id(truth.node) for truth, found in stored)
    aspect_ok = sum(norm(found.label) == norm(truth.aspect) for truth, found in stored)
    value_ok = sum(_same_value(truth, found) for truth, found in stored)
    count = len(world.statements)
    return {
        "slot_f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "slot_pairs": {"same_in_both": tp, "same_only_in_the_graph": fp, "same_only_in_truth": fn},
        "extracted": len(stored) / count,
        "node_correct": node_ok / count,
        "aspect_correct": aspect_ok / count,
        "value_correct": value_ok / count,
        "free_aspects": sum(found.free_aspect for _, found in stored),
        "proportions": {
            "extracted": proportion(len(stored), count),
            "node_correct": proportion(node_ok, count),
            "aspect_correct": proportion(aspect_ok, count),
            "value_correct": proportion(value_ok, count),
        },
    }


def _same_value(truth: TruthStatement, stored: Statement) -> bool:
    a, b = norm_value(truth.value), norm_value(stored.value)
    return a == b or a in b or b in a


@dataclass(slots=True)
class _Flags:
    """What the system reported or did between two statements."""

    #: They shared a conflict at some time.
    conflict: bool = False
    #: They share one that is open: it still asks a person.
    open: bool = False
    #: A person decided a conflict between them; what was replaced then is that person's doing.
    decided: bool = False
    #: (old, new): the old one was superseded or rejected in favour of the new one.
    replaced: tuple[int, int] | None = None

    @property
    def conflict_alone(self) -> bool:
        """A conflict, and nothing replaced unless a person said so."""
        return self.conflict and (self.replaced is None or self.decided)

    def replacement_alone(self, old: int, new: int) -> bool:
        """Exactly this replacement, and no conflict unless a person settled it this way."""
        return self.replaced == (old, new) and (not self.conflict or self.decided)


def _flags(store: GraphStore, statements: dict[int, Statement]) -> tuple[dict[frozenset[int], _Flags], dict[str, int]]:
    """Every pair the system flagged, with the kinds of its flags, and the conflicts by state."""
    flags: dict[frozenset[int], _Flags] = {}
    states = {"open": 0, "closed_by_the_write_path": 0, "decided_by_a_person": 0}
    for conflict in store.list_conflicts(open_only=False):
        decided = product.decided_by_a_person(conflict)
        states["open" if conflict.open else "decided_by_a_person" if decided else "closed_by_the_write_path"] += 1
        for pair in combinations(conflict.statements, 2):
            flag = flags.setdefault(frozenset(pair), _Flags())
            flag.conflict = True
            flag.open = flag.open or conflict.open
            flag.decided = flag.decided or decided
    for statement in statements.values():
        if statement.status in _REPLACED and statement.replaced_by:
            gave_way = (statement.id, statement.replaced_by)
            flags.setdefault(frozenset(gave_way), _Flags()).replaced = gave_way
    return flags, states


def _stands_for(statement: Statement, statements: dict[int, Statement]) -> int:
    """The statement that holds what this one said: itself, or what it was merged into."""
    seen = {statement.id}
    while statement.status == "merged" and statement.replaced_by in statements and statement.replaced_by not in seen:
        statement = statements[statement.replaced_by]
        seen.add(statement.id)
    return statement.id


def _gave_way_to(old: Statement, new: Statement, statements: dict[int, Statement]) -> bool:
    """Was ``old`` replaced, and does the chain of what replaced it lead to ``new``?

    Something said in between may have replaced ``old`` first and have been replaced by
    ``new`` in turn; the change the truth plants was applied all the same. What does not
    count is an ``old`` that gave way to something that never led to ``new``.
    """
    if old.status not in _REPLACED:
        return False
    target, seen, current = _stands_for(new, statements), {old.id}, old
    while current.replaced_by in statements and current.replaced_by not in seen:
        current = statements[current.replaced_by]
        if current.id == target:
            return True
        seen.add(current.id)
    return False


def findings(run: Run, mapped: dict[int, Statement | None]) -> dict:
    """Are planted supersessions, contradictions and duplicates found - and nothing else?"""
    world, store = run.world, run.graph.store
    statements = {statement.id: statement for statement in store.statements_for(None, active_only=False)}
    flags, conflict_states = _flags(store, statements)
    roles = ("supersede", "contradict", "duplicate")
    total = dict.fromkeys(roles, 0)
    detected = dict.fromkeys(roles, 0)
    strict = dict.fromkeys(("supersede", "contradict"), 0)
    direct = 0
    #: planted pair -> does the flag on it (if any) have the kind the truth gives the pair?
    planted: dict[frozenset[int], bool] = {}
    missed: list[str] = []
    missed_strict: list[str] = []
    wrong_kind: list[str] = []
    for truth in world.statements:
        if truth.role == "base":
            continue
        total[truth.role] += 1
        where = f"{truth.role} #{truth.id} ({world.nodes[truth.node].name} / {truth.aspect})"
        new, old = mapped[truth.id], mapped[truth.ref] if truth.ref is not None else None
        if truth.role == "duplicate" and new is None and old is not None and statements[old.id].active:
            detected["duplicate"] += 1  # recognized as known before it was written: the slot holds it once
            continue
        if new is None or old is None:
            missed.append(f"{truth.role} #{truth.id}: statement missing")
            if truth.role in strict:
                missed_strict.append(f"{truth.role} #{truth.id}: statement missing")
            continue
        pair = frozenset((new.id, old.id))
        flag = flags.get(pair, _Flags())
        old_now, new_now = statements[old.id], statements[new.id]
        if truth.role == "supersede":
            found = old_now.status == "superseded" and new_now.active
            strictly = _gave_way_to(old_now, new_now, statements)
            direct += flag.replaced == (old.id, new.id)
            right_kind = flag.replacement_alone(old.id, new.id)
        elif truth.role == "contradict":
            found = flag.conflict
            strictly = flag.open or flag.decided
            right_kind = flag.conflict_alone
        else:
            # A duplicate is dealt with when the pair occupies its slot once - whichever of the
            # two stays (a decision takes over from the proposal that said the same).
            found = strictly = old_now.active != new_now.active
            right_kind = False  # a duplicate is merged, never flagged
        planted[pair] = right_kind
        detected[truth.role] += found
        if truth.role in strict:
            strict[truth.role] += strictly
            if not strictly:
                heir = f", replaced by #{old_now.replaced_by}" if old_now.replaced_by else ""
                missed_strict.append(f"{where}: old #{old.id} {old_now.status}{heir}, new #{new.id} {new_now.status}")
        if not found:
            missed.append(f"{where}: old {old_now.status}, new {new_now.status}")
        if pair in flags and not right_kind:
            done = " and ".join(kind for kind, there in (("in a conflict", flag.conflict), ("replaced", flag.replaced)) if there)
            wrong_kind.append(f"{where}: {done} - {_describe(pair, statements)}")

    # Everything the system flagged or replaced, and whether the truth backs it.
    false = sorted((pair for pair in flags if pair not in planted), key=sorted)
    false_strict = [pair for pair in flags if not planted.get(pair, False)]
    wanted = total["supersede"] + total["contradict"]
    found_as_recorded = detected["supersede"] + detected["contradict"]
    found_strictly = strict["supersede"] + strict["contradict"]
    return {
        "findings_detected": found_as_recorded / wanted if wanted else 1.0,
        "supersessions_detected": detected["supersede"] / max(1, total["supersede"]),
        "contradictions_detected": detected["contradict"] / max(1, total["contradict"]),
        "duplicates_merged": detected["duplicate"] / max(1, total["duplicate"]),
        "false_alarms": len(false) / len(flags) if flags else 0.0,
        "flagged": len(flags),
        "false": len(false),
        "false_alarm_details": [_describe(pair, statements) for pair in false][:_LISTED],
        "missed": missed[:_LISTED],
        "findings_detected_strict": found_strictly / wanted if wanted else 1.0,
        "supersessions_detected_strict": strict["supersede"] / max(1, total["supersede"]),
        "supersessions_replaced_directly": direct,
        "contradictions_detected_strict": strict["contradict"] / max(1, total["contradict"]),
        "false_alarms_strict": len(false_strict) / len(flags) if flags else 0.0,
        "false_strict": len(false_strict),
        "flags_of_the_wrong_kind": wrong_kind[:_LISTED],
        "missed_strict": missed_strict[:_LISTED],
        "conflicts": conflict_states,
        "proportions": {
            "findings_detected": proportion(found_as_recorded, wanted),
            "supersessions_detected": proportion(detected["supersede"], total["supersede"]),
            "contradictions_detected": proportion(detected["contradict"], total["contradict"]),
            "duplicates_merged": proportion(detected["duplicate"], total["duplicate"]),
            "false_alarms": proportion(len(false), len(flags)),
            "findings_detected_strict": proportion(found_strictly, wanted),
            "supersessions_detected_strict": proportion(strict["supersede"], total["supersede"]),
            "contradictions_detected_strict": proportion(strict["contradict"], total["contradict"]),
            "false_alarms_strict": proportion(len(false_strict), len(flags)),
        },
    }


def _describe(pair: frozenset[int], statements: dict[int, Statement]) -> str:
    parts = [statements[statement_id] for statement_id in sorted(pair) if statement_id in statements]
    return " <-> ".join(f"#{s.id} [{s.node} | {s.label} = {s.value}] {s.status}" for s in parts)


# --- reading -------------------------------------------------------------------------------


def _ids(mapped: dict[int, Statement | None], truth_ids) -> set[int]:
    return {stored.id for i in truth_ids if (stored := mapped.get(i)) is not None}


def reading(run: Run, mapped: dict[int, Statement | None], tuning: Tuning | None = None, **limits) -> dict:
    """Direct questions and work orders, read exactly as the hook reads (fresh session each)."""
    world, graph = run.world, run.graph
    reader = Reader(graph, tuning) if tuning else run.service.reader(graph)
    latencies: list[float] = []
    sizes: list[int] = []
    injected_counts: list[int] = []

    def read(text: str, focus: str | None):
        result = reader.read(text, focus=focus, **limits)
        latencies.append(result.milliseconds)
        sizes.append(len(format_reading(graph, result)))
        injected_counts.append(len(result.statements))
        ids = {s.statement.id for s in result.statements} | {s.id for _, found in result.glossary for s in found}
        return ids, result

    hits = by_value = 0
    missed: list[str] = []
    for question in world.questions:
        truth = world.statement(question.statement)
        ids, result = read(question.text, None)
        wanted = _ids(mapped, [truth.id])
        hit = bool(wanted & ids)
        hits += hit
        text = norm(format_reading(graph, result))
        by_value += norm(truth.value) in text
        if not hit:
            missed.append(f"{question.text} -> {world.nodes[truth.node].name} / {truth.aspect} = {truth.value}")

    #: (rule groups that arrived, rule groups expected) per work order.
    orders: list[tuple[int, int]] = []
    for order in world.work_orders:
        focus = run.node_id(order.unit) if order.with_focus else None
        ids, _ = read(order.text, focus)
        orders.append((sum(bool(_ids(mapped, group) & ids) for group in order.expected), len(order.expected)))
    satisfied, groups = sum(found for found, _ in orders), sum(expected for _, expected in orders)
    asked = len(world.questions)
    rule_groups = proportion(satisfied, groups)
    # The groups of one order ride on one prompt and arrive or fail together, so the
    # interval that treats them as independent is too narrow; this one draws whole orders.
    rule_groups["ci95_by_order"] = list(bootstrap(orders, random.Random(_BOOTSTRAP_SEED)))
    return {
        "questions": hits / asked if asked else 0.0,
        "questions_by_value": by_value / asked if asked else 0.0,
        "work_orders": satisfied / groups if groups else 0.0,
        "work_orders_mean": statistics.mean(found / expected for found, expected in orders if expected) if orders else 0.0,
        "latency_p50_ms": statistics.median(latencies) if latencies else 0.0,
        "latency_p95_ms": percentile(latencies, 0.95),
        "chars_median": statistics.median(sizes) if sizes else 0.0,
        "chars_p95": percentile(sizes, 0.95),
        "chars_max": max(sizes, default=0),
        "statements_injected_mean": statistics.mean(injected_counts) if injected_counts else 0.0,
        "missed_questions": missed[:15],
        "proportions": {
            "questions": proportion(hits, asked),
            "questions_by_value": proportion(by_value, asked),
            "work_orders": rule_groups,
        },
    }


NOISE_PROMPTS = (
    "thanks, that looks good",
    "ok",
    "can you explain how a hash map works in general?",
    "what's the weather like today",
    "danke, passt so",
    "what is 17 times 23?",
    "tell me a joke",
    "how do I exit vim?",
    "yes please continue",
    "why is the sky blue?",
    "translate 'good morning' to French",
    "summarize the plot of Hamlet",
    "was ist die Hauptstadt von Australien?",
    "recommend a good book about history",
    "what does HTTP 404 mean?",
    "how many days are in a leap year?",
    "sounds good, go ahead",
    "perfect, thank you!",
    "hmm, not sure about that",
    "lol",
)


def noise(run: Run, tuning: Tuning | None = None, **limits) -> dict:
    """Prompts that have nothing to do with the project should receive nothing."""
    reader = Reader(run.graph, tuning) if tuning else run.service.reader(run.graph)
    counts = [len(reader.read(prompt, **limits).statements) for prompt in NOISE_PROMPTS]
    served = sum(1 for count in counts if count)
    return {
        "noise_prompts_with_injection": served / len(NOISE_PROMPTS),
        "noise_statements_mean": statistics.mean(counts),
        "proportions": {"noise_prompts_with_injection": proportion(served, len(NOISE_PROMPTS))},
    }


def measure(run: Run, tuning: Tuning | None = None, **limits) -> dict:
    """All measures of a run in one flat dictionary, plus diagnostics."""
    mapped = mapping(run)
    result: dict = {"world": run.world.name, "statements": len(run.world.statements), "build_seconds": round(run.seconds, 1)}
    proportions: dict[str, dict] = {}
    parts = (placement(run), slots(run, mapped), findings(run, mapped), reading(run, mapped, tuning, **limits), noise(run, tuning, **limits))
    for part in parts:
        proportions.update(part.pop("proportions"))
        result.update(part)
    result["proportions"] = proportions
    result["checks"] = invariants(run.graph.store)
    result["counts"] = run.graph.store.counts()
    return result


def passed(result: dict) -> dict[str, bool]:
    """The targets by the definitions the acceptance run was recorded with."""
    return {
        "placement": result["placement"] >= TARGETS["placement"],
        "slot_f1": result["slot_f1"] >= TARGETS["slot_f1"],
        "findings": result["findings_detected"] >= TARGETS["findings_detected"] and result["false_alarms"] <= TARGETS["false_alarms"],
        "questions": result["questions"] >= TARGETS["questions"],
        "work_orders": result["work_orders"] >= TARGETS["work_orders"],
        "latency": result["latency_p95_ms"] <= TARGETS["latency_p95_ms"],
        "chars": result["chars_median"] <= TARGETS["chars_median"],
    }


def passed_strict(result: dict) -> dict[str, bool]:
    """The same targets by the stricter definitions, where a measure has one."""
    strict = passed(result)
    strict["placement"] = result["placement_of_all"] >= TARGETS["placement"]
    strict["findings"] = (
        result["findings_detected_strict"] >= TARGETS["findings_detected"]
        and result["false_alarms_strict"] <= TARGETS["false_alarms"]
    )
    return strict
