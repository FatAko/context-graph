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
"""

from __future__ import annotations

import statistics
from itertools import combinations

from contextgraph.formatting import format_reading
from contextgraph.model import Statement
from contextgraph.reader import Reader, Tuning
from contextgraph.text import norm, norm_value

from .catalog import ROOT, THEMES
from .pipeline import Run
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


def percentile(values: list[float], share: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(share * (len(ordered) - 1)))]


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
        parent_is_root = truth.parent is None or world.nodes[truth.parent].role == ROOT
        expected = area[truth.role] if parent_is_root else run.node_id(truth.parent)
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
        "placement_of_all": correct / total,
        "nodes_expected": total,
        "nodes_created": created,
        "nodes_spurious": len(spurious),
        "spurious": spurious[:20],
        "wrong": wrong[:20],
    }


def slots(run: Run, mapped: dict[int, Statement | None]) -> dict:
    """Pairwise F1: do two statements share a slot in the graph exactly when they do in truth?"""
    world = run.world
    system = {
        i: (s.node, norm(s.aspect), norm(s.view)) if s is not None else None for i, s in mapped.items()
    }
    tp = fp = fn = 0
    for a, b in combinations(world.statements, 2):
        same_truth = a.slot == b.slot
        same_system = system[a.id] is not None and system[a.id] == system[b.id]
        tp += same_truth and same_system
        fp += same_system and not same_truth
        fn += same_truth and not same_system
    stored = [t for t in world.statements if mapped[t.id] is not None]
    node_ok = sum(mapped[t.id].node == run.node_id(t.node) for t in stored)
    aspect_ok = sum(norm(mapped[t.id].label) == norm(t.aspect) for t in stored)
    value_ok = sum(_same_value(t, mapped[t.id]) for t in stored)
    count = len(world.statements)
    return {
        "slot_f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "extracted": len(stored) / count,
        "node_correct": node_ok / count,
        "aspect_correct": aspect_ok / count,
        "value_correct": value_ok / count,
        "free_aspects": sum(s.free_aspect for s in mapped.values() if s is not None),
    }


def _same_value(truth: TruthStatement, stored: Statement) -> bool:
    a, b = norm_value(truth.value), norm_value(stored.value)
    return a == b or a in b or b in a


def findings(run: Run, mapped: dict[int, Statement | None]) -> dict:
    """Are planted supersessions, contradictions and duplicates found - and nothing else?"""
    world, store = run.world, run.graph.store
    planted_pairs: set[frozenset[int]] = set()
    detected = {"supersede": 0, "contradict": 0, "duplicate": 0}
    total = {"supersede": 0, "contradict": 0, "duplicate": 0}
    conflicts = store.list_conflicts(open_only=False)
    conflict_pairs = {frozenset(pair) for c in conflicts for pair in combinations(c.statements, 2)}
    missed: list[str] = []
    for truth in world.statements:
        if truth.role == "base":
            continue
        total[truth.role] += 1
        new, old = mapped[truth.id], mapped[truth.ref]
        if truth.role == "duplicate" and new is None and old is not None and store.get_statement(old.id).active:
            detected["duplicate"] += 1  # recognized as known before it was written: the slot holds it once
            continue
        if new is None or old is None:
            missed.append(f"{truth.role} #{truth.id}: statement missing")
            continue
        pair = frozenset((new.id, old.id))
        planted_pairs.add(pair)
        old_now, new_now = store.get_statement(old.id), store.get_statement(new.id)
        if truth.role == "supersede":
            found = old_now.status == "superseded" and new_now.active
        elif truth.role == "contradict":
            found = pair in conflict_pairs
        else:
            # A duplicate is dealt with when the pair occupies its slot once - whichever of the
            # two stays (a decision takes over from the proposal that said the same).
            found = old_now.active != new_now.active
        detected[truth.role] += found
        if not found:
            missed.append(f"{truth.role} #{truth.id} ({world.nodes[truth.node].name} / {truth.aspect}): old {old_now.status}, new {new_now.status}")
    # Everything the system flagged or replaced, and whether the truth backs it.
    flagged: set[frozenset[int]] = set(conflict_pairs)
    for statement in store.statements_for(None, active_only=False):
        if statement.status in ("superseded", "rejected") and statement.replaced_by:
            flagged.add(frozenset((statement.id, statement.replaced_by)))
    false = [pair for pair in flagged if pair not in planted_pairs]
    wanted = total["supersede"] + total["contradict"]

    def describe(pair: frozenset[int]) -> str:
        parts = [store.get_statement(statement_id) for statement_id in sorted(pair)]
        return " <-> ".join(f"#{s.id} [{s.node} | {s.label} = {s.value}] {s.status}" for s in parts)

    return {
        "findings_detected": (detected["supersede"] + detected["contradict"]) / wanted if wanted else 1.0,
        "supersessions_detected": detected["supersede"] / max(1, total["supersede"]),
        "contradictions_detected": detected["contradict"] / max(1, total["contradict"]),
        "duplicates_merged": detected["duplicate"] / max(1, total["duplicate"]),
        "false_alarms": len(false) / len(flagged) if flagged else 0.0,
        "flagged": len(flagged),
        "false": len(false),
        "false_alarm_details": [describe(pair) for pair in sorted(false, key=sorted)][:20],
        "missed": missed[:20],
    }


# --- reading -------------------------------------------------------------------------------


def _ids(mapped: dict[int, Statement | None], truth_ids) -> set[int]:
    return {mapped[i].id for i in truth_ids if mapped.get(i) is not None}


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

    satisfied = groups = 0
    per_order: list[float] = []
    for order in world.work_orders:
        focus = run.node_id(order.unit) if order.with_focus else None
        ids, _ = read(order.text, focus)
        found = sum(bool(_ids(mapped, group) & ids) for group in order.expected)
        satisfied += found
        groups += len(order.expected)
        per_order.append(found / len(order.expected))
    return {
        "questions": hits / len(world.questions),
        "questions_by_value": by_value / len(world.questions),
        "work_orders": satisfied / groups if groups else 0.0,
        "work_orders_mean": statistics.mean(per_order) if per_order else 0.0,
        "latency_p50_ms": statistics.median(latencies),
        "latency_p95_ms": percentile(latencies, 0.95),
        "chars_median": statistics.median(sizes),
        "chars_p95": percentile(sizes, 0.95),
        "chars_max": max(sizes),
        "statements_injected_mean": statistics.mean(injected_counts),
        "missed_questions": missed[:15],
    }


def noise(run: Run, tuning: Tuning | None = None, **limits) -> dict:
    """Prompts that have nothing to do with the project should receive nothing."""
    prompts = [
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
    ]
    reader = Reader(run.graph, tuning) if tuning else run.service.reader(run.graph)
    counts = [len(reader.read(prompt, **limits).statements) for prompt in prompts]
    return {"noise_prompts_with_injection": sum(1 for c in counts if c) / len(prompts), "noise_statements_mean": statistics.mean(counts)}


def measure(run: Run, tuning: Tuning | None = None, **limits) -> dict:
    """All measures of a run in one flat dictionary, plus diagnostics."""
    mapped = mapping(run)
    result = {"world": run.world.name, "statements": len(run.world.statements), "build_seconds": round(run.seconds, 1)}
    result.update(placement(run))
    result.update(slots(run, mapped))
    result.update(findings(run, mapped))
    result.update(reading(run, mapped, tuning, **limits))
    result.update(noise(run, tuning, **limits))
    result["counts"] = run.graph.store.counts()
    return result


def passed(result: dict) -> dict[str, bool]:
    return {
        "placement": result["placement"] >= TARGETS["placement"],
        "slot_f1": result["slot_f1"] >= TARGETS["slot_f1"],
        "findings": result["findings_detected"] >= TARGETS["findings_detected"] and result["false_alarms"] <= TARGETS["false_alarms"],
        "questions": result["questions"] >= TARGETS["questions"],
        "work_orders": result["work_orders"] >= TARGETS["work_orders"],
        "latency": result["latency_p95_ms"] <= TARGETS["latency_p95_ms"],
        "chars": result["chars_median"] <= TARGETS["chars_median"],
    }
