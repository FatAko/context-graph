"""The ``/context-graph`` commands. Each returns plain text; nothing here calls a model
except ``ontology test``, which exists to exercise the extraction."""

from __future__ import annotations

import re
import shlex
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .. import paths, templates
from ..config import ConfigError
from ..errors import ContextGraphError, Invalid, NotFound
from ..extraction import Context, extract
from ..focus import focus_scope
from ..formatting import format_conflicts
from ..graph import Graph
from ..llm import LlmError
from ..placement import NodeRef, fits_parent
from ..store import StoreError
from ..structure import SyncReport
from .core import NOT_BOUND, Service, graph_exists
from .sessions import Session

SUBCOMMANDS = ("new", "focus", "reload", "validate", "ontology", "unassigned", "move", "conflicts", "status", "unbind", "help")
_NEW = re.compile(r"^new\s+(\S+)(?:\s+--template[= ](\S+))?$", re.IGNORECASE)
#: ``ontology`` lists this many free aspects, the most used ones.
_FREE_ASPECTS_SHOWN = 30

HELP = """\
/context-graph                      list graphs; answer with a number or name to bind this session
/context-graph <name>               bind this session to a graph
/context-graph new <name> [--template <t>]   create a graph from a template and bind it
/context-graph focus <id or name>   set the focus; `focus off` clears it
/context-graph reload               load and validate scaffold.yaml, ontology.yaml, settings.yaml, guide.md
/context-graph validate             check the files without loading them; show placement drift
/context-graph ontology             show the ontology and free aspects that are candidates for it
/context-graph ontology test        run every example through the extraction and compare types
/context-graph unassigned           list nodes parked without a proper parent
/context-graph move <node> <parent> re-hang a node
/context-graph conflicts            list open conflicts
/context-graph status               graph, focus, provider, queue, counters
/context-graph unbind               detach this session from its graph"""

_RULES_READING = (
    "Stored rules, decisions and facts that match a prompt are added to it automatically as a CONTEXT GRAPH block: "
    "follow them, and let the more specific scope win. Entries marked 'proposed' are not decisions; 'extracted' "
    "entries were structured automatically from what someone said. Tools: cg_search to look something up, "
    "cg_neighborhood to see what surrounds a node."
)
#: With capture on, storing what the user typed a second time would only produce duplicates and conflicts.
_RULES_WRITING = {
    True: (
        "What the user types is captured automatically - never store it again. Use cg_remember only for durable "
        "knowledge that would otherwise be lost: something that came out of the work and the user confirmed, or what "
        "the user asks you to record."
    ),
    False: (
        "Nothing is captured automatically in this graph: use cg_remember to store a durable rule, decision or fact "
        "the user states (not one-off instructions)."
    ),
}
_RULES_DECISIONS = (
    "Decisions are the user's: never call cg_resolve or cg_forget without an explicit decision by the user, and when "
    "an entry carries an open-conflict warning, ask before relying on it."
)


def agent_rules(capture: bool) -> str:
    """What a session is told once about working with the graph."""
    return f"{_RULES_READING} {_RULES_WRITING[capture]} {_RULES_DECISIONS}"


# --- entry points -------------------------------------------------------------------


def run(service: Service, session: Session, arguments: str, cwd: str = "") -> str:
    """Execute one ``/context-graph`` command line (without the command name itself)."""
    words = _words(arguments)
    if not words:
        return _list_graphs(service, session)
    head, rest = words[0].lower(), words[1:]
    if head == "help":
        return HELP
    if head == "new":
        return _new(service, session, rest)
    if head not in SUBCOMMANDS:
        return _bind(service, session, words[0], cwd)
    if head == "status" and not session.bound:
        return _status(service, session)
    if not session.bound:
        return NOT_BOUND
    graph = service.graph(session.graph)
    if head == "focus":
        return _focus(service, session, graph, rest)
    if head == "reload":
        return _reload(service, session, graph, cwd)
    if head == "validate":
        return _validate(service, graph, cwd)
    if head == "ontology":
        if rest[:1] == ["test"]:
            return ontology_test_text(service, session, graph)
        return ontology_text(service, graph, with_guide=False)
    if head == "unassigned":
        return _unassigned(graph)
    if head == "move":
        return _move(graph, rest)
    if head == "conflicts":
        return format_conflicts(graph)
    if head == "unbind":
        name = session.graph
        service.unbind(session)
        return f'This session is no longer bound to "{name}".'
    return _status(service, session)


def _words(arguments: str) -> list[str]:
    """A command line split the way a shell would; an unfinished quote is taken literally."""
    try:
        return shlex.split(arguments)
    except ValueError:
        return arguments.split()


def choose(service: Service, session: Session, text: str, cwd: str = "") -> str | None:
    """If the previous command offered a choice of graphs and this prompt picks one, bind it.

    Anything else withdraws the offer and is treated as a normal prompt (returns None).
    """
    offered = session.choices
    if offered:
        service.sessions.offer(session, [])
    answer = text.strip()
    if not offered or len(answer) > 100:
        return None
    if answer.isdigit() and 1 <= int(answer) <= len(offered):
        return _bind(service, session, offered[int(answer) - 1], cwd)
    if answer in offered:
        return _bind(service, session, answer, cwd)
    if _NEW.match(answer):
        return _new(service, session, _words(answer)[1:])
    return None


def session_start(service: Service, session: Session, source: str, cwd: str) -> str:
    """What a starting session is told. Empty if the session has nothing to do with a graph."""
    if source in ("clear", "compact"):
        session.memory.clear()  # the context window forgot what it was shown
    repo, problems = service.repo_for(cwd)
    notes: list[str] = []
    refusal = ""
    if problems:
        notes.append(".contextgraph.yaml is invalid and was ignored:\n" + "\n".join(f"  {p}" for p in problems))
    if repo is not None and (not session.bound or session.repo_file or source == "startup"):
        if graph_exists(repo.graph):
            try:
                service.bind(session, repo.graph, repo=repo)
            except ContextGraphError as error:
                refusal = str(error)
                notes.append(f'Could not bind to graph "{repo.graph}" from .contextgraph.yaml:\n{error}')
        else:
            notes.append(
                f'.contextgraph.yaml names the graph "{repo.graph}", which does not exist on this machine. '
                f"Create it with /context-graph new {repo.graph}."
            )
    graph: Graph | None = None
    if session.bound:
        try:
            graph = service.graph(session.graph)
        except ContextGraphError as error:
            if str(error) != refusal:  # said already
                notes.append(f'The graph "{session.graph}" this session is bound to cannot be opened:\n{error}')
    if graph is None:
        return "\n".join(f"ContextGraph: {note}" for note in notes)
    counts = graph.store.counts()
    focus = f"focus: {graph.path(session.focus)}" if session.focus else "no focus set"
    rules = agent_rules(graph.behavior.capture)
    lines = [f'ContextGraph: this session uses the context graph "{graph.name}" ({focus}). {rules}']
    if counts["conflicts_open"]:
        lines.append(f"There are {counts['conflicts_open']} open conflict(s) in the graph; cg_conflicts lists them.")
    if graph.load_problems:
        lines.append(_problems_text(graph))
    lines += [f"ContextGraph: {note}" for note in notes]
    return "\n".join(lines)


# --- binding ------------------------------------------------------------------------


def _list_graphs(service: Service, session: Session) -> str:
    names = paths.list_graphs()
    available = ", ".join(templates.list_templates())
    if not names:
        service.sessions.offer(session, [])
        return (
            "There are no context graphs on this machine yet.\n"
            f"Create one with /context-graph new <name> [--template <t>] (templates: {available})."
        )
    service.sessions.offer(session, names)
    lines = ["Context graphs on this machine:"]
    for number, name in enumerate(names, 1):
        mark = "  (bound to this session)" if name == session.graph else ""
        lines.append(f"  {number}. {name}{mark}")
    lines.append(
        f"Answer with a number or a name to bind this session, or with `new <name>` to create a graph "
        f"(templates: {available})."
    )
    return "\n".join(lines)


def _bind(service: Service, session: Session, name: str, cwd: str) -> str:
    if not paths.GRAPH_NAME.match(name):
        return f"'{name}' is not a valid graph name (letters, digits, '_', '.', '-')."
    if not graph_exists(name):
        existing = ", ".join(paths.list_graphs()) or "none"
        return f'There is no graph "{name}" (existing: {existing}). Create it with /context-graph new {name}.'
    repo, problems = service.repo_for(cwd)
    if repo is not None and repo.graph != name:
        repo = None  # the repository belongs to another graph; its files do not apply
    try:
        graph = service.bind(session, name, repo=repo)
    except ConfigError as error:
        return f'Graph "{name}" cannot be opened, its files are invalid:\n{error}'
    except StoreError as error:
        return f'Graph "{name}" cannot be opened: {error}'
    return _bound_text(graph, session, problems)


def _bound_text(graph: Graph, session: Session, repo_problems: list[str] | None = None) -> str:
    counts = graph.store.counts()
    default = graph.store.get_node(graph.default_focus())
    if session.focus:
        focus = f"Focus: {graph.path(session.focus)}"
    else:
        where = f'"{default.name}"' if default and default.parent is not None else "the root"
        focus = f"No focus set; statements that name no node go to {where}. Set one with /context-graph focus <id or name>."
    lines = [
        f'This session is now bound to the context graph "{graph.name}".',
        focus,
        f"Content: {counts['nodes']} nodes, {counts['statements_active']} active statements, "
        f"{counts['documents']} documents, {counts['conflicts_open']} open conflicts, {counts['unassigned']} unassigned nodes.",
    ]
    if graph.load_problems:
        lines.append(_problems_text(graph))
    if repo_problems:
        lines.append(".contextgraph.yaml is invalid and was ignored:\n" + "\n".join(f"  {p}" for p in repo_problems))
    return "\n".join(lines)


def _problems_text(graph: Graph) -> str:
    listed = "\n".join(f"  {p}" for p in graph.load_problems)
    return f"The files of this graph are invalid; the last valid state stays active until they are fixed:\n{listed}"


def _new(service: Service, session: Session, words: list[str]) -> str:
    template = templates.DEFAULT_TEMPLATE
    names: list[str] = []
    index = 0
    while index < len(words):
        word = words[index]
        if word == "--template" and index + 1 < len(words):
            template, index = words[index + 1], index + 2
        elif word.startswith("--template="):
            template, index = word.split("=", 1)[1], index + 1
        else:
            names.append(word)
            index += 1
    if len(names) != 1:
        return "Usage: /context-graph new <name> [--template <t>]"
    name = names[0]
    if name.lower() in SUBCOMMANDS:
        return f"'{name}' is a command of /context-graph and cannot be a graph name."
    try:
        written = templates.create_graph(name, template)
    except templates.GraphExists:
        return f'Graph "{name}" already exists. Bind it with /context-graph {name}.'
    except Invalid as error:
        return str(error)
    graph = service.bind(session, name)
    folder = paths.graph_dir(name)
    return "\n".join(
        [
            f'Created the context graph "{name}" from template "{template}" in {folder}',
            f"Files: {', '.join(written)}. Edit them to fit the project, then run /context-graph reload.",
            _bound_text(graph, session),
        ]
    )


def _focus(service: Service, session: Session, graph: Graph, words: list[str]) -> str:
    reference = " ".join(words).strip()
    if not reference:
        return f"Focus: {graph.path(session.focus)}" if session.focus else "No focus set."
    if reference.lower() == "off":
        service.set_focus(session, None)
        return "Focus cleared."
    try:
        path = service.set_focus(session, reference)
    except NotFound as error:
        return str(error)
    return f"Focus: {path}"


# --- files --------------------------------------------------------------------------


def _reload(service: Service, session: Session, graph: Graph, cwd: str) -> str:
    repo, repo_problems = service.repo_for(cwd)
    if repo is not None and repo.graph != graph.name:
        repo = None
    examples_before = _examples(graph)
    try:
        report: SyncReport = graph.reload(repo, service.config)
    except ConfigError as error:
        return "The files are invalid. Nothing was changed; the last valid state stays active:\n" + "\n".join(
            f"  {p}" for p in error.problems
        )
    lines = ["Files loaded and valid."]
    for label, ids in (("created", report.created), ("updated", report.updated), ("moved", report.moved), ("removed", report.removed), ("adopted", report.adopted)):
        if ids:
            lines.append(f"Scaffold nodes {label}: {', '.join(ids)}")
    lines += [f"Warning: {w}" for w in graph.warnings()]
    if repo_problems:
        lines.append(".contextgraph.yaml is invalid and was ignored:\n" + "\n".join(f"  {p}" for p in repo_problems))
    if session.focus and graph.store.get_node(session.focus) is None:
        service.set_focus(session, None)
        lines.append("The focus node no longer exists; focus cleared.")
    drift = graph.placer.drift()
    if drift:
        lines.append(f"{len(drift)} node(s) would now be placed elsewhere; see /context-graph validate.")
    if _examples(graph) != examples_before:
        # The ontology test runs on every change of the examples; it must not hold up the reload.
        service.in_background(lambda: run_ontology_test(service, session, graph))
        lines.append("The examples changed: the ontology test is running; /context-graph ontology shows its result.")
    return "\n".join(lines)


def _examples(graph: Graph) -> list[tuple[str, str]]:
    return [(t.id, example) for t in graph.ontology.types.values() for example in t.examples]


def _validate(service: Service, graph: Graph, cwd: str) -> str:
    repo, repo_problems = service.repo_for(cwd)
    if repo is not None and repo.graph != graph.name:
        repo = None
    report = graph.validate(repo, service.config)
    lines: list[str] = []
    if repo_problems:
        lines.append(".contextgraph.yaml is invalid:\n" + "\n".join(f"  {p}" for p in repo_problems))
    if report.problems:
        lines.append(f"{len(report.problems)} problem(s). /context-graph reload would change nothing:")
        lines += [f"  {p}" for p in report.problems]
        return "\n".join(lines)
    lines.append("The files are valid.")
    lines += [f"Warning: {w}" for w in report.warnings]
    if report.drift:
        lines.append(f"{len(report.drift)} node(s) would be placed elsewhere under these files (nothing is moved automatically):")
        lines += [f"  {node.id} ({node.name}, {node.type}): {reason}" for node, reason in report.drift[:50]]
        if len(report.drift) > 50:
            lines.append(f"  ... and {len(report.drift) - 50} more")
        lines.append("Re-hang a node with /context-graph move <node> <parent>.")
    else:
        lines.append("Every node sits where the current rules would place it.")
    return "\n".join(lines)


# --- ontology -----------------------------------------------------------------------


def ontology_text(service: Service, graph: Graph, *, with_guide: bool) -> str:
    """The ontology as text: for humans via the command, with prose and guide for ``cg_ontology``."""
    ontology = graph.ontology
    lines = [f'Ontology of "{graph.name}"', "", "Node types:"]
    for t in ontology.types.values():
        place = "scaffold only" if t.scaffold_only else f"anchor {', '.join(t.anchor)}"
        extra = (f"; below {', '.join(t.parents)}" if t.parents else "") + (f"; ids {t.id_pattern}" if t.id_pattern else "")
        lines.append(f"- {t.id} ({place}{extra}){' [glossary]' if t.glossary else ''}: {t.description}")
        if t.use_when:
            lines.append(f"    use when: {t.use_when}")
        if t.not_when:
            lines.append(f"    not when: {t.not_when}")
    lines += ["", "Aspects:"]
    for a in ontology.aspects.values():
        views = f" [views: {', '.join(a.views)}]" if a.views else ""
        value = f"-> {', '.join(a.target)} via {a.edge}" if a.value_type == "reference" else a.value_type
        scope = f"; for {', '.join(a.applies_to)}" if a.applies_to else ""
        guard = "; protected (humans only)" if a.protected else ""
        lines.append(f"- {a.name}{views}: {a.cardinality}, {value}{scope}{guard}. {a.description}")
    if ontology.edges:
        lines += ["", "Edges:"] + [f"- {e.id}: {e.description} / {e.reverse}" for e in ontology.edges.values()]
    free = graph.store.aspect_usage(except_aspects=ontology.aspects, limit=_FREE_ASPECTS_SHOWN)
    if free:
        lines += ["", "Free aspects in use (not in ontology.yaml; candidates to add):"]
        lines += [f"- {use.label} ({use.statements}x), e.g. {'; '.join(use.examples)}" for use in free]
    tested = service.ontology_tests.get(graph.name)
    if tested:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(tested["at"]))
        lines += ["", f"Last ontology test ({when}): {tested['passed']} of {tested['total']} examples gave the expected type."]
    if with_guide and graph.files.guide:
        lines += ["", "Guide:", graph.files.guide]
    return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class ExampleResult:
    type: str
    example: str
    got: tuple[str, ...]
    error: str = ""

    @property
    def passed(self) -> bool:
        return self.type in self.got


def run_ontology_test(service: Service, session: Session, graph: Graph, workers: int = 6) -> list[ExampleResult]:
    """Send every example of every type through the extraction; nothing is written."""
    focus = graph.default_focus()
    context = Context(focus=focus, scope=focus_scope(graph.store, focus), author="example")
    route = service.route_for(graph, session.routing)

    def check(case: tuple[str, str]) -> ExampleResult:
        type_id, example = case
        try:
            proposals = extract(graph, example, context, service.llm, route).proposals
        except LlmError as error:
            return ExampleResult(type_id, example, (), str(error))
        got: dict[str, None] = {}
        for proposal in proposals:
            resolution = graph.placer.resolve(NodeRef(proposal.node, proposal.type, proposal.parent), focus=focus)
            got.setdefault(resolution.type or f"refused ({resolution.error})")
        return ExampleResult(type_id, example, tuple(got))

    cases = _examples(graph)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(check, cases))
    service.ontology_tests[graph.name] = {
        "at": time.time(),
        "total": len(results),
        "passed": sum(r.passed for r in results),
    }
    return results


def ontology_test_text(service: Service, session: Session, graph: Graph) -> str:
    results = run_ontology_test(service, session, graph)
    if not results:
        return "No type has examples. Add `examples:` to types in ontology.yaml to test the extraction against them."
    failed = [r for r in results if not r.passed]
    lines = [f"{len(results) - len(failed)} of {len(results)} examples gave the expected type."]
    for result in failed:
        outcome = result.error or (", ".join(result.got) if result.got else "no statement extracted")
        lines.append(f'  expected {result.type}, got {outcome}: "{result.example}"')
    if failed:
        lines.append("Sharpen description, use_when and not_when of the types involved, or fix the example.")
    return "\n".join(lines)


# --- structure ----------------------------------------------------------------------


def _unassigned(graph: Graph) -> str:
    nodes = graph.store.nodes(unassigned=True)
    if not nodes:
        return "No unassigned nodes."
    lines = [f"{len(nodes)} unassigned node(s) - created without a known parent of the right type:"]
    for node in nodes[:100]:
        definition = graph.ontology.types.get(node.type)
        wanted = " or ".join(definition.parents) if definition and definition.parents else "?"
        lines.append(f"  {node.id} ({node.name}, {node.type}) - now below {node.parent}, belongs below a {wanted}")
    if len(nodes) > 100:
        lines.append(f"  ... and {len(nodes) - 100} more")
    lines.append("Re-hang with /context-graph move <node> <parent>.")
    return "\n".join(lines)


def _move(graph: Graph, words: list[str]) -> str:
    if len(words) != 2:
        return "Usage: /context-graph move <node> <parent> (ids, names or aliases; quote names with spaces)"
    node = graph.placer.recognize(words[0], focus=graph.default_focus())
    parent = graph.placer.recognize(words[1], focus=graph.default_focus())
    if node is None or parent is None:
        missing = words[0] if node is None else words[1]
        return f"No node '{missing}' in graph '{graph.name}'."
    if node.scaffold:
        return f"'{node.name}' is a scaffold node; move it in scaffold.yaml."
    definition = graph.ontology.types.get(node.type)
    fits = definition is None or fits_parent(definition, parent.type)
    try:
        with graph.store.transaction():  # re-hung, marked and noted - or none of it
            graph.store.move_node(node.id, parent.id)
            graph.store.mark_unassigned(node.id, not fits)
            graph.store.log("node_moved", {"node": node.id, "parent": parent.id})
    except StoreError as error:
        return f"Cannot move: {error}"
    note = "" if fits else f" It stays marked unassigned: a {node.type} belongs below a {' or '.join(definition.parents)}."
    return f"Moved '{node.name}' below '{parent.name}'.{note}"


# --- status -------------------------------------------------------------------------


def _status(service: Service, session: Session) -> str:
    status = service.status(session)
    lines = [f"ContextGraph {status['version']} - service running for {_duration(status['uptime_seconds'])} (pid {status['pid']}, port {status['port']})"]
    bound = status.get("session")
    if bound:
        counts = bound["counts"]
        lines += [
            f"Graph: {bound['graph']}",
            f"Focus: {bound['focus_path'] or '(none; default ' + bound['default_focus'] + ')'}",
            f"Provider: {bound['provider']}; models: extract {bound['models'].get('extract', '?')}, check {bound['models'].get('check', '?')}",
            f"Behaviour: capture {'on' if bound['behavior']['capture'] else 'off'}, free aspects {bound['behavior']['free_aspects']}, "
            f"focus mode {bound['behavior']['focus_mode']}, max {bound['behavior']['max_statements']} statements above relevance {bound['behavior']['min_relevance']}",
            f"Content: {counts['nodes']} nodes ({counts['unassigned']} unassigned), {counts['statements_active']} active statements "
            f"({counts['statements_superseded']} superseded, {counts['statements_merged']} merged, {counts['statements_rejected']} rejected), "
            f"{counts['edges']} edges, {counts['documents']} documents, {counts['conflicts_open']} open conflicts",
            f"This session has been shown {bound['seen_in_session']} statement(s).",
        ]
        if bound["file_problems"]:
            lines.append("File problems (last valid state active):")
            lines += [f"  {p}" for p in bound["file_problems"]]
    else:
        lines.append("This session is not bound to a graph.")
        lines.append(f"Graphs: {', '.join(status['graphs']) or 'none'}")
    counters = status["counters"]
    llm = status["llm"]
    lines.append(
        f"Queue: {status['queue']} prompt(s) waiting for extraction, "
        f"{(bound or {}).get('counts', {}).get('check_queue', 0)} statement(s) waiting for the checker"
    )
    lines.append(
        f"Since start: {counters.get('prompts', 0)} prompts read, {counters.get('statements_injected', 0)} statements injected, "
        f"{counters.get('captured', 0)} prompts captured, {counters.get('extractions', 0)} extracted; "
        f"model calls {llm['calls']} (+{llm['cache_hits']} cached), ${llm['cost_usd']:.4f}"
    )
    lines.append(f"Embedding model: {status['embedder']}")
    for label, key in (("Last error", "last_error"), ("config.yaml", "config_error")):
        if status[key]:
            lines.append(f"{label}: {status[key]}")
    return "\n".join(lines)


def _duration(seconds: float) -> str:
    minutes = int(seconds // 60)
    if minutes < 60:
        return f"{minutes} min"
    return f"{minutes // 60} h {minutes % 60} min"
