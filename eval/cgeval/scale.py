"""The scale test: many cheap agents fill one graph in parallel; then we look at how it holds up.

No known truth here - this complements the synthetic worlds, it does not
replace them. Measured:

* read latency on a graph of 10,000 statements and more: the reader alone, the
  reader with formatting, and what a prompt really waits for - a whole hook call,
* the share of nodes parked as unassigned,
* conflicts per 1,000 statements, and where they come from,
* that the graph is in a state the product promises (``checks``),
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

import os
import random
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import yaml

from contextgraph import client, paths, templates
from contextgraph.config.settings import GlobalConfig
from contextgraph.formatting import format_reading
from contextgraph.graph import Graph
from contextgraph.llm import LlmError, route
from contextgraph.model import Node
from contextgraph.placement import fits_parent
from contextgraph.reader import Reader
from contextgraph.service import commands
from contextgraph.service.core import Service
from contextgraph.service.http import make_server
from contextgraph.writer import Proposal

from . import live, product, records
from .catalog import CATALOG
from .checks import invariants, violated
from .stats import percentile, proportion, spread

GRAPH = "meridian"
AGENT_MODEL = "claude-haiku-5-5"
BATCH = 25
READ_PROMPTS = 300
#: A whole hook call takes a tenth of a second; this many are enough for a percentile.
HOOK_PROMPTS = 150
#: The software template parks nothing: none of its types has a parent rule that its
#: anchor does not satisfy, so "no node unassigned" could not come out differently. With
#: this rule a task belongs to a feature or a bug, and a task that an agent invents
#: without saying to which one is left for a human to hang.
PARENT_RULES = {"task": ["feature", "bug"]}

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


def add_parent_rules(graph: str) -> dict[str, list[str]]:
    """Give the graph's ontology the parent rules of this test. Returns what was changed."""
    path = paths.graph_dir(graph) / "ontology.yaml"
    ontology = yaml.safe_load(path.read_text(encoding="utf-8"))
    for type_id, parents in PARENT_RULES.items():
        ontology["types"][type_id]["parents"] = list(parents)
    path.write_text(yaml.safe_dump(ontology, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return {type_id: list(parents) for type_id, parents in PARENT_RULES.items()}


def run(home: Path, *, agent_statements: int = 3000, total: int = 10500, workers: int = 8, hook: bool = True) -> dict:
    os.environ["CG_HOME"] = str(home)
    templates.create_graph(GRAPH, "software")
    result: dict = {"agent_statements_asked": agent_statements, "target_total": total, "parent_rules_added": add_parent_rules(GRAPH)}
    service = Service(llm=product.llm(), background=True, idle_hours=0)
    server = make_server(service, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ["CG_PORT"] = str(server.server_address[1])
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
        result["agent_nodes"] = len(agent_nodes)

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
        result["llm"] = service.llm.statistics()
        result.update(look(graph, agent_nodes, outcomes))
        result["placement_sample"] = placement_sample(graph, agent_nodes)
        result["conflict_sample"] = conflict_sample(graph)
        hook_prompts = [text for text, _ in prompts(asked_about(graph, agent_nodes), HOOK_PROMPTS)]
    finally:
        server.shutdown()
        server.server_close()
        service.close()
    if hook:
        result["hook"] = timed_hook(home, hook_prompts)
    return result


def remeasure(home: Path, recorded: dict, *, hook: bool = False) -> dict:
    """Everything the kept graph of a scale run can still tell, without a model.

    What only the run itself knew - how the agents fared, how long writing took - is
    carried over from its record.
    """
    os.environ["CG_HOME"] = str(home)
    service = Service(llm=product.llm(), background=False)
    kept = ("agent_statements_asked", "target_total", "parent_rules_added", "agent_seconds", "agent_statements_produced",
            "agent_outcomes", "write_ms_p50", "write_ms_p95", "after_agents", "filler_statements", "filler_seconds", "llm")  # fmt: skip
    result: dict = {key: recorded[key] for key in kept if key in recorded}
    try:
        graph = service.graph(GRAPH)
        created = graph.store.nodes(scaffold=False)  # in the order they were created: the agents' first
        # A record from before the number was kept: the nodes after the agents, less the scaffold (the root is in neither count).
        by_agents = recorded["after_agents"]["nodes"] - (len(graph.store.nodes(scaffold=True)) - 1)
        agent_nodes = created[: recorded.get("agent_nodes", by_agents)]
        result["agent_nodes"] = len(agent_nodes)
        result.update(look(graph, agent_nodes, recorded["agent_outcomes"]))
        hook_prompts = [text for text, _ in prompts(asked_about(graph, agent_nodes), HOOK_PROMPTS)]
    finally:
        service.close()
    if hook:
        result["hook"] = timed_hook(home, hook_prompts)
    return result


def look(graph: Graph, agent_nodes: list[Node], outcomes: dict[str, int]) -> dict:
    """What the filled graph shows: sizes, conflicts and their origin, parked nodes, the reader's time, the checks."""
    counts = graph.store.counts()
    stored = sum(v for k, v in counts.items() if k.startswith("statements_"))
    agent_total = max(1, sum(outcomes.values()) - outcomes.get("refused", 0) - outcomes.get("error", 0))
    result: dict = {
        "counts": counts,
        "statements_total": stored,
        "conflicts_per_1000_agent_statements": 1000 * counts["conflicts_open"] / agent_total,
    }
    result.update(parked(graph, agent_nodes))
    result.update(latency(graph, agent_nodes))
    result.update(conflict_breakdown(graph))
    result["checks"] = invariants(graph.store)
    return result


def timed_hook(home: Path, hook_prompts: list[str]) -> dict:
    """Whole hook calls against the real service. Comes last and must never cost the run:
    if the service cannot be started or the hook does not bind, the result says so."""
    try:
        return live.hook_latency(home, GRAPH, hook_prompts)
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}


def parked(graph: Graph, agent_nodes: list[Node]) -> dict:
    """The share of nodes parked as unassigned - and whether the ontology can park any at all.

    A type can be parked only if it has a parent rule that one of its anchors does not
    satisfy. Where no type is like that, a share of zero says nothing and none is reported.
    """
    store = graph.store
    can_be_parked = sorted(
        definition.id
        for definition in graph.ontology.creatable_types
        if definition.parents
        and any(not fits_parent(definition, anchor.type) for anchor in map(store.get_node, definition.anchor) if anchor is not None)
    )
    now = [node for node in (store.get_node(node.id) for node in agent_nodes) if node is not None]
    waiting = sum(node.unassigned for node in now)
    of_those = proportion(waiting, sum(node.type in can_be_parked for node in now))
    return {
        "unassigned_possible_for": can_be_parked,
        "unassigned_share": waiting / len(now) if can_be_parked and now else None,
        "unassigned_among_those_types": of_those if can_be_parked else None,
    }


def asked_about(graph: Graph, agent_nodes: list[Node]) -> list[Node]:
    """The nodes the timed prompts name: the agents' own - or, if every call of theirs failed, what is there."""
    return agent_nodes or graph.store.nodes(scaffold=False)


def prompts(nodes: list[Node], count: int, seed: int = 9) -> list[tuple[str, str | None]]:
    """Questions and work orders about the graph's components, never the same prompt twice: (text, focus)."""
    rng = random.Random(seed)
    components = [n for n in nodes if n.type == "component"] or nodes
    aspects = ["indentation", "owner", "database", "test framework", "error handling", "purpose", "status", "linter"]
    verbs = ["Implement retry handling in", "Refactor the input validation of", "Write unit tests for", "Fix the timeout bug in", "Deploy the new version of"]
    made: list[tuple[str, str | None]] = []
    for index in range(count if components else 0):
        node = rng.choice(components)
        if index % 2:
            made.append((f"What is the {rng.choice(aspects)} of {node.name}? ({index})", None))
        else:
            made.append((f"{rng.choice(verbs)} {node.name} step {index}.", node.id if index % 4 == 0 else None))
    return made


def latency(graph: Graph, nodes: list[Node], count: int = READ_PROMPTS) -> dict:
    """The reader's own time on the full graph: questions and work orders, with and without focus.

    ``read_ms`` is the time inside ``Reader.read`` and nothing else: recognition, search
    and ranking for one-sentence prompts of sessions without a memory. ``read_formatted_ms``
    adds turning the reading into the text a session receives. Neither contains the HTTP
    round trip or the hook process; ``hook`` in the result of a run does.
    """
    reader = Reader(graph)
    reader.read("warm up the reader")
    timings: list[float] = []
    formatted: list[float] = []
    sizes: list[int] = []
    for text, focus in prompts(asked_about(graph, nodes), count):
        reading = reader.read(text, focus=focus)
        started = time.perf_counter()
        format_reading(graph, reading)
        timings.append(reading.milliseconds)
        formatted.append(reading.milliseconds + (time.perf_counter() - started) * 1000)
        sizes.append(len(reading.statements))
    read, with_formatting = spread(timings), spread(formatted)
    return {
        "read_prompts": len(timings),
        "read_measures": "Reader.read alone, one-sentence prompts, no session memory; without formatting, HTTP and the hook process",
        "read_ms_p50": read["p50"],
        "read_ms_p95": read["p95"],
        "read_ms_max": read["max"],
        "read_formatted_ms_p50": with_formatting["p50"],
        "read_formatted_ms_p95": with_formatting["p95"],
        "read_statements_mean": round(statistics.mean(sizes), 1) if sizes else 0.0,
    }


def conflict_breakdown(graph: Graph) -> dict:
    """Where the open conflicts come from: the deterministic slot check at write time or the
    checker afterwards, and whether they span one node or two.

    A conflict is the checker's if the checker judged one of its pairs incompatible. That
    is read from the pairs the checker has judged, which are kept for good - the journal
    is not, and a breakdown that leans on it loses whatever happened before its last
    5,000 entries.
    """
    store = graph.store
    by_checker = product.incompatible_pairs(store)
    origins: dict[str, int] = {}
    project_wide = 0
    contested: set[int] = set()
    largest = 0
    root = graph.default_focus()
    for conflict in store.list_conflicts(open_only=True):
        nodes = {statement.node for statement in store.get_statements(conflict.statements)}
        pairs = {frozenset(pair) for pair in combinations(conflict.statements, 2)}
        from_checker = "checker" in conflict.note or bool(pairs & by_checker)
        origin = ("checker, " if from_checker else "slot check, ") + ("two nodes" if len(nodes) > 1 else "one node")
        origins[origin] = origins.get(origin, 0) + 1
        project_wide += nodes == {root}
        contested.update(conflict.statements)
        largest = max(largest, len(conflict.statements))
    return {
        "conflicts_by_origin": dict(sorted(origins.items())),
        "conflicts_origin_from": "the pairs the checker judged",
        "conflicts_on_the_project_node": project_wide,
        "statements_in_conflicts": len(contested),
        "largest_conflict": largest,
    }


def conflict_sample(graph: Graph, size: int = 30, seed: int = 17) -> list[dict]:
    rng = random.Random(seed)
    conflicts = graph.store.list_conflicts(open_only=True)
    sample = []
    for conflict in rng.sample(conflicts, min(size, len(conflicts))):
        statements = graph.store.get_statements(conflict.statements)
        sample.append(
            {
                "kind": conflict.kind,
                "note": conflict.note,
                "statements": [f"{graph.path(s.node)} | {s.label} = {s.value} :: {s.text}" for s in statements],
            }
        )
    return sample


def placement_sample(graph: Graph, nodes: list[Node], size: int = 50, seed: int = 13) -> list[dict]:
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


def placements_text(result: dict) -> str:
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
    return "\n".join(lines) + "\n"


def conflicts_text(result: dict) -> str:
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
    return "\n".join(lines)


def write_samples(result: dict, record: Path) -> None:
    """The two samples for a human, beside the record of the run and under its name."""
    records.write(record.with_name(f"{record.stem}-placements.md"), placements_text(result))
    records.write(record.with_name(f"{record.stem}-conflicts.md"), conflicts_text(result))


def show(result: dict) -> None:
    counts = result["counts"]
    produced = result.get("agent_statements_produced", "?")
    print(f"scale: {result['statements_total']} statements ({produced} by agents in {result.get('agent_seconds', '?')} s), {counts['nodes']} nodes")
    print(
        f"  the reader alone: p50 {result['read_ms_p50']} ms, p95 {result['read_ms_p95']} ms, max {result['read_ms_max']} ms; "
        f"with formatting p50 {result['read_formatted_ms_p50']} ms, p95 {result['read_formatted_ms_p95']} ms"
    )
    hook = result.get("hook")
    if hook and "error" not in hook:
        print(
            f"  a whole hook call: p50 {hook['hook_ms']['p50']} ms, p95 {hook['hook_ms']['p95']} ms "
            f"(HTTP round trip p50 {hook['http_ms']['p50']} ms; a session that is not bound p50 {hook['hook_unbound_ms']['p50']} ms; "
            f"bare interpreter p50 {hook['interpreter_ms']['p50']} ms)"
        )
    elif hook:
        print(f"  a whole hook call could not be timed: {hook['error']}")
    if "write_ms_p50" in result:
        print(f"  write p50 {result['write_ms_p50']:.1f} ms, p95 {result['write_ms_p95']:.1f} ms; outcomes {result['agent_outcomes']}")
    if result["unassigned_possible_for"]:
        among = result["unassigned_among_those_types"]
        print(
            f"  unassigned {result['unassigned_share']:.1%} of the agents' nodes; of the {among['of']} that can be parked "
            f"({', '.join(result['unassigned_possible_for'])}): {among['count']}"
        )
    else:
        print("  unassigned: not measurable - no type of this ontology can be parked")
    print(
        f"  {result['conflicts_per_1000_agent_statements']:.1f} open conflicts per 1,000 agent statements; by origin: "
        f"{result['conflicts_by_origin']}; on the project node alone: {result['conflicts_on_the_project_node']}; "
        f"{result['statements_in_conflicts']} statements involved, largest conflict {result['largest_conflict']}"
    )
    for name in violated(result["checks"]):
        check = result["checks"][name]
        print(f"  VIOLATED {name.replace('_', ' ')}: {check['count']}, e.g. {'; '.join(check['examples'][:3])}")
