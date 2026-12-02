"""The scale test: many cheap agents fill one graph in parallel; then we look at how it holds up.

No known truth here - this complements the synthetic worlds, it does not
replace them. Measured:

* read latency (p50, p95) on a graph of 10,000 statements and more,
* the share of nodes parked as unassigned,
* conflicts per 1,000 statements,
* a sample of 50 placements, written to a file for a human to judge.

Agents are instances of the extraction-class model, each responsible for its
own corner of a large fictional product and all free to state project-wide
conventions (which is where they collide). They write through the HTTP
service concurrently, as ``cg_remember`` calls with explicit structure. To
reach the target size at reasonable cost, deterministic filler statements
about further components are added through the same write path; the filler
is not put to the checker.
"""

from __future__ import annotations

import json
import os
import random
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

from contextgraph import client, templates
from contextgraph.config.settings import GlobalConfig
from contextgraph.llm import LlmError, route
from contextgraph.reader import Reader
from contextgraph.service import commands
from contextgraph.service.core import Service
from contextgraph.service.http import make_server
from contextgraph.writer import Proposal

from . import product
from .catalog import CATALOG
from .measure import percentile

GRAPH = "meridian"
AGENT_MODEL = "claude-haiku-5-5"
BATCH = 25

AREAS = [
    ("Payments", ["Card Gateway", "Refund Service", "Payout Scheduler", "Fraud Scoring", "Ledger Sync"]),
    ("Catalog", ["Product Importer", "Price Engine", "Image Pipeline", "Search Suggest", "Category Tree"]),
    ("Logistics", ["Shipment Tracker", "Label Printer", "Carrier Adapter", "Returns Desk", "Warehouse Sync"]),
    ("Identity", ["Login Service", "Session Store", "Permission Engine", "Audit Trail", "Device Registry"]),
    ("Messaging", ["Mail Composer", "Push Dispatcher", "Template Studio", "Bounce Handler", "Digest Builder"]),
    ("Analytics", ["Event Collector", "Metric Rollup", "Funnel Explorer", "Export Job", "Anomaly Watch"]),
    ("Checkout", ["Cart Service", "Tax Calculator", "Promo Engine", "Address Validator", "Order Composer"]),
    ("Platform", ["Config Service", "Job Runner", "Feature Toggle", "Rate Shield", "Secrets Broker"]),
]

AGENT_SYSTEM = """\
You are an engineer on the {area} team of Meridian, a large commerce platform. Your team owns these components:
{components}.

You record durable knowledge in the team's context graph. Produce exactly {batch} NEW statements as a JSON list.
Each statement is an object with these fields:
- "node": what it is about - one of your components, a sub-part of one (give a path, e.g. ["Card Gateway", "Retry Queue"]),
  a person on your team, a feature, bug or task you invent, a tool you use, an ADR like "ADR-12 Idempotent refunds",
  a domain term, or "" for a rule that holds for the whole Meridian project.
- "type": the node type from the vocabulary below (omit for "").
- "aspect": a name from the vocabulary below, verbatim, with a view in parentheses where it has views.
- "value": short and canonical. For reference aspects, the name of the other node.
- "kind": rule | decision | fact | preference
- "activity": code | test | versioning | operations | design | organization | general
- "statement": one complete, self-contained sentence.

Be realistic and specific; spread over many aspects and nodes; about one statement in eight is a project-wide rule.
Do not repeat statements from "ALREADY WRITTEN". Respond ONLY with the JSON list.

VOCABULARY
{vocabulary}"""


def filler(count: int, seed: int = 5) -> list[Proposal]:
    """Deterministic statements about components nobody asked about."""
    rng = random.Random(seed)
    first = ["Order", "Invoice", "Stock", "Coupon", "Review", "Wishlist", "Voucher", "Loyalty", "Supplier", "Returns",
             "Pricing", "Bundle", "Gift", "Subscription", "Delivery", "Pickup", "Customs", "Currency", "Rating", "Media"]  # fmt: skip
    second = ["Router", "Mailer", "Indexer", "Exporter", "Importer", "Scheduler", "Validator", "Renderer", "Monitor",
              "Archiver", "Resolver", "Notifier", "Planner", "Reconciler", "Aggregator", "Dispatcher", "Estimator",
              "Normalizer", "Splitter", "Merger"]  # fmt: skip
    names = [f"{a} {b}" for a in first for b in second]
    rng.shuffle(names)
    excluded = {
        "Docstring Style", "Working Agreement", "Decision", "Rationale", "Role", "Status", "Priority", "Deadline",
        "Effort", "Location", "Command", "Naming", "Release Process",
    }  # fmt: skip
    software = [spec for name, spec in CATALOG.items() if spec.values and name not in excluded]
    made: list[Proposal] = []
    seen: set[tuple[str, str, str]] = set()
    while len(made) < count:
        name, spec = rng.choice(names), rng.choice(software)
        value = rng.choice(spec.values)
        if (name, spec.name, value) in seen or (spec.cardinality == "single" and (name, spec.name, "") in seen):
            continue
        seen.update({(name, spec.name, value), (name, spec.name, "")})
        text = f"For the {name} component, {spec.description.rstrip('.').lower()}: {value}."
        made.append(
            Proposal(aspect=spec.name, value=value, text=text, node=(name,), type="component", kind=spec.kind, activity=spec.activity)
        )
    return made


def run(home: Path, *, agent_statements: int = 3000, total: int = 10500, workers: int = 8) -> dict:
    os.environ["CG_HOME"] = str(home)
    templates.create_graph(GRAPH, "software")
    service = Service(llm=product.llm(), background=True, idle_hours=0)
    server = make_server(service, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ["CG_PORT"] = str(server.server_address[1])
    result: dict = {"agent_statements_asked": agent_statements, "target_total": total}
    try:
        graph = service.graph(GRAPH)
        session = service.session("scale")
        service.bind(session, GRAPH)
        vocabulary = commands.ontology_text(service, graph, with_guide=False)
        environment = route("auto", GlobalConfig()).environment
        llm = product.llm()
        outcomes: dict[str, int] = {}
        lock = threading.Lock()
        write_ms: list[float] = []

        def agent(index: int) -> int:
            """One agent: asks its model for batches and writes them through the HTTP service."""
            area, components = AREAS[index % len(AREAS)]
            system = AGENT_SYSTEM.format(area=area, components=", ".join(components), batch=BATCH, vocabulary=vocabulary)
            written: list[str] = []
            rounds = agent_statements // (workers * BATCH)
            for round_number in range(rounds):
                prompt = f"Round {round_number + 1}.\nALREADY WRITTEN (node · aspect):\n" + "\n".join(written[-150:])
                try:
                    batch = llm.ask_json(prompt, system=system, model=AGENT_MODEL, environment=environment)
                except LlmError:
                    continue
                for item in batch if isinstance(batch, list) else []:
                    if not isinstance(item, dict):
                        continue
                    arguments = {key: item.get(key) for key in ("node", "type", "aspect", "value", "kind", "activity")}
                    arguments["statement"] = item.get("statement") or item.get("text") or ""
                    started = time.perf_counter()
                    try:
                        answer = client.post("/tool/remember", {"session": "scale", "arguments": arguments}, timeout=60)
                        outcome = (answer.get("results") or [{}])[0].get("outcome", "refused")
                    except client.ServiceError:
                        outcome = "error"
                    with lock:
                        write_ms.append((time.perf_counter() - started) * 1000)
                        outcomes[outcome] = outcomes.get(outcome, 0) + 1
                    written.append(f"{item.get('node')} · {item.get('aspect')}")
            return len(written)

        started = time.time()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            produced = sum(pool.map(agent, range(workers)))
        result["agent_seconds"] = round(time.time() - started)
        result["agent_statements_produced"] = produced
        result["agent_outcomes"] = outcomes
        result["write_ms_p50"] = statistics.median(write_ms) if write_ms else 0.0
        result["write_ms_p95"] = percentile(write_ms, 0.95)

        after_agents = graph.store.counts()
        result["after_agents"] = after_agents
        agent_nodes = graph.store.nodes(scaffold=False)
        result["unassigned_share"] = after_agents["unassigned"] / max(1, after_agents["nodes"])

        missing = max(0, total - sum(v for k, v in after_agents.items() if k.startswith("statements_")))
        started = time.time()
        for proposal in filler(missing):
            written = graph.writer.write(proposal, source="extraction", author="filler", focus=graph.default_focus())
            if written.statement is not None:
                # Mass, not subject: filler skips the checker (near-identical sentences, one model call each).
                graph.store.finish_check(written.statement.id)
        result["filler_statements"] = missing
        result["filler_seconds"] = round(time.time() - started, 1)

        service.drain(timeout=3600, check=True)
        counts = graph.store.counts()
        stored = sum(v for k, v in counts.items() if k.startswith("statements_"))
        result["counts"] = counts
        result["statements_total"] = stored
        agent_total = max(1, sum(outcomes.values()) - outcomes.get("refused", 0) - outcomes.get("error", 0))
        result["conflicts_per_1000_agent_statements"] = 1000 * counts["conflicts_open"] / agent_total
        result["llm"] = service.llm.statistics()

        result.update(latency(graph, agent_nodes))
        result.update(conflict_breakdown(graph))
        result["placement_sample"] = placement_sample(graph, agent_nodes)
        result["conflict_sample"] = conflict_sample(graph)
    finally:
        server.shutdown()
        server.server_close()
        service.close()
    return result


def latency(graph, nodes, prompts: int = 300, seed: int = 9) -> dict:
    """Read latency on the full graph: questions and work orders, with and without focus, never the same prompt twice."""
    rng = random.Random(seed)
    reader = Reader(graph)
    components = [n for n in nodes if n.type == "component"] or nodes
    aspects = ["indentation", "owner", "database", "test framework", "error handling", "purpose", "status", "linter"]
    verbs = ["Implement retry handling in", "Refactor the input validation of", "Write unit tests for", "Fix the timeout bug in", "Deploy the new version of"]
    reader.read("warm up the reader")
    timings: list[float] = []
    sizes: list[int] = []
    for index in range(prompts):
        node = rng.choice(components)
        if index % 2:
            text, focus = f"What is the {rng.choice(aspects)} of {node.name}? ({index})", None
        else:
            text, focus = f"{rng.choice(verbs)} {node.name} step {index}.", node.id if index % 4 == 0 else None
        reading = reader.read(text, focus=focus)
        timings.append(reading.milliseconds)
        sizes.append(len(reading.statements))
    return {
        "read_prompts": prompts,
        "read_ms_p50": round(statistics.median(timings), 2),
        "read_ms_p95": round(percentile(timings, 0.95), 2),
        "read_ms_max": round(max(timings), 2),
        "read_statements_mean": round(statistics.mean(sizes), 1),
    }


def conflict_breakdown(graph) -> dict:
    """Where the open conflicts come from: the deterministic slot check at write time or the
    checker afterwards (told apart by the journal), and whether they span one node or two."""
    store = graph.store
    by_checker = {
        frozenset((entry["new"], entry["old"]))
        for entry in store.journal(kind="checked", limit=1_000_000)
        if entry.get("relation") in ("contradicts", "supersedes")
    }
    origins: dict[str, int] = {}
    project_wide = 0
    contested: set[int] = set()
    largest = 0
    root = graph.default_focus()
    for conflict in store.list_conflicts(open_only=True):
        nodes = {store.get_statement(statement_id).node for statement_id in conflict.statements}
        pairs = {frozenset(pair) for pair in combinations(conflict.statements, 2)}
        from_checker = "checker" in conflict.note or bool(pairs & by_checker)
        origin = ("checker, " if from_checker else "slot check, ") + ("two nodes" if len(nodes) > 1 else "one node")
        origins[origin] = origins.get(origin, 0) + 1
        project_wide += nodes == {root}
        contested.update(conflict.statements)
        largest = max(largest, len(conflict.statements))
    return {
        "conflicts_by_origin": dict(sorted(origins.items())),
        "conflicts_on_the_project_node": project_wide,
        "statements_in_conflicts": len(contested),
        "largest_conflict": largest,
    }


def conflict_sample(graph, size: int = 30, seed: int = 17) -> list[dict]:
    rng = random.Random(seed)
    conflicts = graph.store.list_conflicts(open_only=True)
    sample = []
    for conflict in rng.sample(conflicts, min(size, len(conflicts))):
        statements = [graph.store.get_statement(statement_id) for statement_id in conflict.statements]
        sample.append(
            {
                "kind": conflict.kind,
                "note": conflict.note,
                "statements": [f"{graph.path(s.node)} | {s.label} = {s.value} :: {s.text}" for s in statements],
            }
        )
    return sample


def placement_sample(graph, nodes, size: int = 50, seed: int = 13) -> list[dict]:
    rng = random.Random(seed)
    chosen = rng.sample(nodes, min(size, len(nodes)))
    sample = []
    for node in chosen:
        statements = graph.store.statements_for([node.id])[:2]
        sample.append(
            {
                "node": node.name,
                "type": node.type,
                "path": graph.path(node.id),
                "unassigned": node.unassigned,
                "statements": [f"[{s.label}] {s.text}" for s in statements],
            }
        )
    return sample


def write_sample(result: dict, path: Path) -> None:
    lines = [
        "# Scale test: 50 placements for human review",
        "",
        "Each row is a node an agent created. Judge whether its type and its place in the tree are right.",
        "",
        "| # | node | type | placed at | first statements | right? |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for index, item in enumerate(result["placement_sample"], 1):
        flag = " (unassigned)" if item["unassigned"] else ""
        statements = "<br>".join(s.replace("|", "/") for s in item["statements"]) or "-"
        lines.append(f"| {index} | {item['node']} | {item['type']} | {item['path']}{flag} | {statements} |  |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_conflicts(result: dict, path: Path) -> None:
    lines = [
        "# Scale test: open conflicts for human review",
        "",
        "A random sample of the conflicts that were open at the end. Judge whether each one is a real",
        "contradiction that a human should decide.",
        "",
    ]
    for index, item in enumerate(result["conflict_sample"], 1):
        lines.append(f"**{index}. {item['kind']}** - {item['note'] or 'no note'}")
        lines += [f"- {statement}" for statement in item["statements"]]
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def save(result: dict, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "scale.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    write_sample(result, folder / "scale-placements.md")
    write_conflicts(result, folder / "scale-conflicts.md")
