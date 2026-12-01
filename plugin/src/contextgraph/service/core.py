"""The service: one process per machine that holds the graphs and does the work.

Reading is synchronous and never calls a model. Writing and checking happen
in two background threads: one turns captured prompts into statements, the
other looks at new statements for duplicates and contradictions.
"""

from __future__ import annotations

import contextlib
import logging
import os
import queue
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .. import __version__, client, paths
from ..checker import Checker, CheckReport
from ..config import ConfigError, GlobalConfig, RepoFile, load_global_config, read_repo_file
from ..constants import (
    CAPTURE_MAX_CHARS,
    CAPTURE_MIN_CHARS,
    NEIGHBORHOOD_MAX_DEPTH,
    NEIGHBORHOOD_MAX_FANOUT,
    SOURCE_AGENT,
    SOURCE_EXTRACTION,
)
from ..documents import read_document, write_document
from ..embedding import Embedder, EmbeddingUnavailable, get_embedder
from ..extraction import Context, extract
from ..focus import focus_scope
from ..formatting import SEARCH_EXCERPT_CHARS, format_conflicts, format_reading
from ..graph import Graph
from ..llm import Llm, LlmError, Route, route
from ..reader import Reader
from ..store import HIERARCHY_EDGE
from ..writer import Proposal, ProposalError, WriteResult
from .sessions import Session, Sessions

log = logging.getLogger("contextgraph")

CHECK_INTERVAL_SECONDS = 5.0
#: How long to wait before trying again to load an embedding model that could not be loaded.
EMBEDDER_RETRY_SECONDS = 60.0
#: An explicit search may reach further down the ranking than automatic injection does.
SEARCH_RELEVANCE_SHARE = 0.6
NOT_BOUND = "This session is not bound to a context graph. Bind one with /context-graph <name>."


@dataclass(frozen=True, slots=True)
class CaptureJob:
    """A prompt waiting for extraction, with everything about its session that matters later."""

    graph: str
    text: str
    focus: str | None
    author: str
    session: str
    routing: dict[str, str] = field(default_factory=dict)


class Service:
    def __init__(
        self,
        *,
        embedder: Embedder | None = None,
        llm: Llm | None = None,
        background: bool = True,
        idle_hours: float | None = None,
        on_idle: Callable[[], None] | None = None,
    ):
        self.started = time.time()
        # With background threads the model is loaded by the warm-up thread, never by a request.
        self.embedder = embedder if embedder is not None else get_embedder(on_demand=not background)
        self.llm = llm or Llm()
        self.sessions = Sessions()
        self.counters: Counter[str] = Counter()
        self.last_error = ""
        self.embedder_state = "loading"
        self._next_warm_up = 0.0
        self.last_request = time.time()
        self._graphs: dict[str, Graph] = {}
        self._readers: dict[str, tuple[str, Reader]] = {}
        #: Result of the last ontology test per graph: {at, total, passed}.
        self.ontology_tests: dict[str, dict] = {}
        self._lock = threading.RLock()
        self._queue: queue.Queue[CaptureJob] = queue.Queue()
        self._stop = threading.Event()
        self._config: GlobalConfig = GlobalConfig()
        self._config_stamp: float | None = -1.0
        self.config_error = ""
        self._idle_seconds = (float(os.environ.get("CG_IDLE_HOURS", "12")) if idle_hours is None else idle_hours) * 3600
        self._on_idle = on_idle
        self._threads: list[threading.Thread] = []
        self.sessions.prune()
        if background:
            for target in (self._warm_up, self._write_loop, self._check_loop):
                thread = threading.Thread(target=target, name=target.__name__, daemon=True)
                thread.start()
                self._threads.append(thread)
        else:
            self._warm_up()

    # --- configuration and graphs ----------------------------------------------------

    @property
    def config(self) -> GlobalConfig:
        """config.yaml, reloaded when it changes. An invalid file keeps the last valid one active."""
        path = paths.config_file()
        try:
            stamp = path.stat().st_mtime
        except OSError:
            stamp = None
        if stamp != self._config_stamp:
            self._config_stamp = stamp
            try:
                self._config = load_global_config()
                self.config_error = ""
            except ConfigError as error:
                self.config_error = str(error)
                log.warning("config.yaml is invalid, keeping the last valid configuration: %s", error)
        return self._config

    def graph(self, name: str, repo: RepoFile | None = None) -> Graph:
        """An open graph; opened on first use."""
        with self._lock:
            opened = self._graphs.get(name)
            if opened is None:
                if not paths.graph_dir(name).is_dir():
                    raise LookupError(f"There is no graph '{name}'. Create it with /context-graph new {name}.")
                opened = Graph.open(name, repo=repo, embedder=self.embedder, config=self.config)
                self._graphs[name] = opened
                self._fill_vectors(opened)
            return opened

    def open_graphs(self) -> list[Graph]:
        with self._lock:
            return list(self._graphs.values())

    def reader(self, graph: Graph) -> Reader:
        with self._lock:
            cached = self._readers.get(graph.name)
            if cached is None or cached[0] != graph.files.fingerprint:
                cached = (graph.files.fingerprint, Reader(graph))
                self._readers[graph.name] = cached
            return cached[1]

    def route_for(self, graph: Graph, routing: dict[str, str] | None) -> Route:
        provider = graph.files.settings.provider or self.config.provider
        return route(provider, self.config, caller=routing or {})

    def _fill_vectors(self, graph: Graph) -> None:
        try:
            graph.ensure_vectors()
        except Exception as error:  # never let housekeeping break a request
            self._note("vectors", error)

    # --- sessions --------------------------------------------------------------------

    def session(self, session_id: str, cwd: str = "", routing: dict[str, str] | None = None) -> Session:
        """The session of a request. Clients that do not know their id fall back to the
        most recent bound session of their working directory."""
        self.last_request = time.time()
        if not session_id and cwd:
            latest = self.sessions.latest_in(cwd)
            if latest is not None:
                return latest
        session = self.sessions.get(session_id or "unknown")
        if session.id.startswith("cli:"):
            session.transient = True
        if cwd:
            session.cwd = cwd
        if routing is not None:
            session.routing = {k: v for k, v in routing.items() if client.is_routing_variable(k)}
        return session

    def bound(self, session_id: str, cwd: str = "") -> tuple[Session, Graph]:
        """The bound session of a tool call and its graph.

        A client may report a stale session id (after ``/clear`` the id changes while
        the MCP server keeps running); then the latest bound session of the same
        working directory is meant.
        """
        session = self.session(session_id, cwd)
        if not session.bound and cwd:
            fallback = self.sessions.latest_in(cwd)
            log.debug("tool call from unbound session %r in %s: falling back to %s", session_id, cwd, fallback and fallback.id)
            session = fallback or session
        if not session.bound:
            raise LookupError(NOT_BOUND)
        return session, self.graph(session.graph)

    def cli_session(self, graph_name: str, author: str = "") -> Session:
        """A session for the command line: bound to one graph, never persisted."""
        session = self.sessions.get(f"cli:{graph_name}")
        session.transient = True
        session.author = author or session.author
        if session.graph != graph_name:
            self.bind(session, graph_name)
        return session

    def bind(self, session: Session, name: str, *, repo: RepoFile | None = None) -> Graph:
        """Bind a session to a graph. Files are (re)loaded; invalid files keep the last valid state."""
        with self._lock:
            already_open = name in self._graphs
            graph = self.graph(name, repo)
            if already_open and (repo is not None or graph.changed_on_disk(repo, self.config)):
                # On invalid files the last valid state stays; graph.load_problems has the details.
                with contextlib.suppress(ConfigError):
                    graph.reload(repo, self.config)
            if session.graph != name:
                session.memory.clear()
            session.graph = name
            session.bound_at = time.time()
            session.repo_file = str(repo.path) if repo else ""
            self.sessions.offer(session, [])
            self.set_focus(session, repo.focus if repo and repo.focus else None, save=False)
            self.sessions.save(session)
            return graph

    def unbind(self, session: Session) -> None:
        session.graph, session.focus, session.focus_label, session.repo_file = None, None, "", ""
        session.memory.clear()
        self.sessions.save(session)

    def set_focus(self, session: Session, reference: str | None, *, save: bool = True) -> str:
        """Set or clear the focus. Returns the display path of the new focus ('' if cleared)."""
        if not session.bound:
            raise LookupError(NOT_BOUND)
        graph = self.graph(session.graph)
        if not reference:
            session.focus, session.focus_label = None, ""
        else:
            node = graph.placer.recognize(reference, focus=session.focus or graph.default_focus())
            if node is None:
                raise LookupError(f"No node '{reference}' in graph '{graph.name}'. Use its id, name or an alias.")
            session.focus, session.focus_label = node.id, node.name
        if save:
            self.sessions.save(session)
        return graph.path(session.focus) if session.focus else ""

    def repo_for(self, cwd: str) -> tuple[RepoFile | None, list[str]]:
        """The repository file that applies in a directory, and its problems if it is invalid."""
        found = paths.find_repo_file(cwd)
        if found is None:
            return None, []
        repo, problems = read_repo_file(found)
        return repo, [str(p) for p in problems]

    # --- reading ---------------------------------------------------------------------

    def prompt(self, session: Session, text: str) -> dict:
        """Context for a prompt, and capture of the prompt for extraction."""
        if not session.bound:
            return {}
        graph = self.graph(session.graph)
        self.counters["prompts"] += 1
        self.capture(session, graph, text)  # first: what was said is kept even if reading fails
        try:
            reading = self.reader(graph).read(text, focus=session.focus, memory=session.memory)
            context = format_reading(graph, reading)
        except Exception as error:
            self._note("reading", error)
            return {"context": "", "statements": 0, "milliseconds": 0.0}
        self.counters["statements_injected"] += len(reading.statements)
        return {"context": context, "statements": len(reading.statements), "milliseconds": round(reading.milliseconds, 1)}

    def search(self, session: Session, graph: Graph, query: str, limit: int = 10) -> str:
        """Search as the read path does, without deduplication."""
        limit = max(1, min(int(limit or 10), 50))
        reading = self.reader(graph).read(
            query,
            focus=session.focus,
            memory=None,
            limit=limit,
            min_relevance=graph.behavior.min_relevance * SEARCH_RELEVANCE_SHARE,
            sections=5,
            search=True,
        )
        return format_reading(graph, reading, excerpt_chars=SEARCH_EXCERPT_CHARS) or "No matching entries found."

    def neighborhood(self, session: Session, graph: Graph, reference: str, depth: int = 1) -> str:
        node = graph.placer.recognize(reference, focus=session.focus or graph.default_focus())
        if node is None:
            raise LookupError(f"No node '{reference}' in graph '{graph.name}'.")
        depth = max(1, min(int(depth or 1), NEIGHBORHOOD_MAX_DEPTH))
        around = graph.store.neighbors(node.id, depth=depth, max_fanout=NEIGHBORHOOD_MAX_FANOUT)
        names = {n.id: n for n, _ in around.nodes}
        lines = [f"NEIGHBORHOOD of {graph.path(node.id)} [{node.type}] - {len(around.nodes)} nodes, {len(around.edges)} links, depth {depth}"]
        for hop in range(1, depth + 1):
            here = [f"{n.name} [{n.type}, id {n.id}]" for n, distance in around.nodes if distance == hop]
            if here:
                lines.append(f"Hop {hop}: " + "; ".join(here))
        typed = [e for e in around.edges if e.type != HIERARCHY_EDGE]
        if typed:
            lines.append("Edges:")
            lines += [f"- {names[e.source].name} -{e.type}-> {names[e.target].name} (#{e.statement})" for e in typed if e.source in names and e.target in names]
        below = [e for e in around.edges if e.type == HIERARCHY_EDGE and e.source in names and e.target in names]
        if below:
            lines.append("Hierarchy (child < parent): " + "; ".join(f"{names[e.source].name} < {names[e.target].name}" for e in below))
        own = graph.store.statements_for([node.id])[-8:]
        if own:
            lines.append(f"Statements on {node.name}:")
            lines += [f"- [{s.kind} · {s.label}] {s.text} (#{s.id})" for s in own]
        if around.truncated:
            cut = ", ".join(f"{reason}={count}" for reason, count in sorted(around.truncated.items()))
            lines.append(f"Truncated: {cut} (nodes with more than {NEIGHBORHOOD_MAX_FANOUT} links are not expanded)")
        return "\n".join(lines)

    # --- writing ---------------------------------------------------------------------

    def capture(self, session: Session, graph: Graph, text: str) -> bool:
        """Queue a prompt for extraction, if this graph captures prompts."""
        stripped = text.strip()
        if not graph.behavior.capture or len(stripped) < CAPTURE_MIN_CHARS or stripped.startswith("/"):
            return False
        self._queue.put(
            CaptureJob(graph.name, stripped[:CAPTURE_MAX_CHARS], session.focus, session.author or "user", session.id, dict(session.routing))
        )
        self.counters["captured"] += 1
        return True

    def remember(
        self,
        session: Session,
        graph: Graph,
        statement: str,
        fields: dict | None = None,
        *,
        source: str = SOURCE_AGENT,
    ) -> list[WriteResult]:
        """Write at once - as an agent through ``cg_remember``, as a human from the command line.

        With ``aspect`` and ``value`` given nothing is asked of a model; otherwise
        the statement is structured by the extraction model first.
        """
        statement = (statement or "").strip()
        if not statement:
            raise ValueError("cg_remember needs a statement.")
        fields = {k: v for k, v in (fields or {}).items() if v not in (None, "")}
        focus = session.focus or graph.default_focus()
        author = "agent" if source == SOURCE_AGENT else (session.author or "user")
        if fields.get("aspect") and fields.get("value"):
            try:
                proposals = [Proposal.from_raw({**fields, "text": statement})]
            except ProposalError as error:
                raise ValueError(str(error)) from None
        else:
            context = Context(focus=focus, scope=focus_scope(graph.store, focus), author=author)
            proposals = extract(graph, statement, context, self.llm, self.route_for(graph, session.routing)).proposals
        results = [graph.writer.write(p, source=source, author=author, session=session.id, focus=focus) for p in proposals]
        for result in results:
            self.counters[f"written_{result.outcome}"] += 1
        return results

    def _extract(self, job: CaptureJob) -> list[WriteResult]:
        graph = self.graph(job.graph)
        focus = job.focus or graph.default_focus()
        context = Context(focus=focus, scope=focus_scope(graph.store, focus), author=job.author)
        extraction = extract(graph, job.text, context, self.llm, self.route_for(graph, job.routing))
        self.counters["extractions"] += 1
        self.counters["proposals_dropped"] += len(extraction.dropped)
        results = []
        for proposal in extraction.proposals:
            result = graph.writer.write(proposal, source=SOURCE_EXTRACTION, author=job.author, session=job.session, focus=focus)
            self.counters[f"written_{result.outcome}"] += 1
            results.append(result)
        return results

    def check(self, graph: Graph, routing: dict[str, str] | None = None, limit: int = 20) -> CheckReport:
        report = Checker(graph, self.llm).run(self.route_for(graph, routing), limit=limit)
        self.counters["checked"] += report.checked
        if report.errors:
            self.last_error = f"checker: {report.errors[-1]}"
        return report

    # --- documents and decisions -----------------------------------------------------

    def read_document(self, graph: Graph, key: str, section: str = "") -> str:
        return read_document(graph, key, section)

    def write_document(self, session: Session, graph: Graph, key: str, text: str, node: str = "") -> str:
        written = write_document(graph, key, text, node=node, author="agent" if not session.author else session.author)
        document = written.document
        state = f"version {document.version}" if written.new_version else f"unchanged (version {document.version})"
        where = f", assigned to {graph.path(document.node)}" if document.node else ""
        return f"Stored document '{document.key}' ({document.title}): {state}, {written.sections} section(s){where}."

    def conflicts(self, graph: Graph) -> str:
        return format_conflicts(graph)

    def resolve(self, session: Session, graph: Graph, conflict: int, winner: int) -> str:
        resolved = graph.writer.resolve_conflict(int(conflict), int(winner), by=session.author or "user")
        losers = ", ".join(f"#{s}" for s in resolved.statements if s != resolved.winner)
        return f"Conflict C{resolved.id} resolved: #{resolved.winner} holds; {losers} no longer active."

    def forget(self, session: Session, graph: Graph, statement: int) -> str:
        forgotten = graph.writer.forget(int(statement), by=session.author or "user")
        return f"Statement #{forgotten.id} is now rejected (it stays in the history): {forgotten.text}"

    # --- status ----------------------------------------------------------------------

    def status(self, session: Session | None = None) -> dict:
        status = {
            "version": __version__,
            "root": str(client.plugin_root()),
            "pid": os.getpid(),
            "home": str(paths.home()),
            "port": paths.port(),
            "uptime_seconds": round(time.time() - self.started),
            "embedder": f"{getattr(self.embedder, 'name', 'none')} ({self.embedder_state})",
            "llm": self.llm.statistics(),
            "queue": self._queue.unfinished_tasks,
            "graphs": paths.list_graphs(),
            "open_graphs": [g.name for g in self.open_graphs()],
            "sessions_bound": len(self.sessions.bound()),
            "counters": dict(self.counters),
            "last_error": self.last_error,
            "config_error": self.config_error,
        }
        if session is not None and session.bound:
            graph = self.graph(session.graph)
            provider = graph.files.settings.provider or self.config.provider
            try:
                effective = self.route_for(graph, session.routing)
                provider_text = provider if provider == effective.provider else f"{provider} -> {effective.provider}"
                models = {"extract": effective.extract_model, "check": effective.check_model}
            except LlmError as error:
                provider_text, models = f"{provider} (unusable: {error})", {}
            status["session"] = {
                "graph": graph.name,
                "focus": session.focus,
                "focus_path": graph.path(session.focus) if session.focus else "",
                "default_focus": graph.default_focus(),
                "provider": provider_text,
                "models": models,
                "behavior": graph.behavior.to_snapshot(),
                "counts": graph.store.counts(),
                "file_problems": [str(p) for p in graph.load_problems],
                "sources": graph.files.sources or {},
                "seen_in_session": len(session.memory.statements),
            }
        return status

    # --- background ------------------------------------------------------------------

    def _warm_up(self) -> None:
        if self.embedder is None:
            self.embedder_state = "disabled"
            return
        try:
            self.embedder.load()
            self.embedder.embed(["warm up"])
            self.embedder_state = "ready"
        except EmbeddingUnavailable as error:
            self.embedder_state = f"unavailable: {error}"
            self._next_warm_up = time.time() + EMBEDDER_RETRY_SECONDS
            log.warning("embedding model unavailable, reading falls back to full text: %s", error)
            return
        for graph in self.open_graphs():
            self._fill_vectors(graph)

    def _write_loop(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._extract(job)
            except Exception as error:
                self._note("extraction", error)
            finally:
                self._queue.task_done()

    def _check_loop(self) -> None:
        while not self._stop.wait(CHECK_INTERVAL_SECONDS):
            if self._queue.unfinished_tasks:
                continue  # writing first; checking half-written batches wastes calls
            for graph in self.open_graphs():
                try:
                    if graph.store.pending_checks(1):
                        self.check(graph, self._routing_of(graph.name))
                except Exception as error:
                    self._note("checker", error)
            if self.embedder_state.startswith("unavailable") and time.time() >= self._next_warm_up:
                self._warm_up()
            if self.embedder_state == "ready":
                for graph in self.open_graphs():  # statements written while the model was loading
                    self._fill_vectors(graph)
            idle = time.time() - self.last_request
            if self._idle_seconds and idle > self._idle_seconds and self._on_idle is not None:
                log.info("idle for %.1f h, shutting down", idle / 3600)
                self._on_idle()
                return

    def _routing_of(self, graph_name: str) -> dict[str, str]:
        sessions = [s for s in self.sessions.bound() if s.graph == graph_name]
        latest = max(sessions, key=lambda s: s.last_seen, default=None)
        return dict(latest.routing) if latest else {}

    def drain(self, timeout: float = 600.0, *, check: bool = True) -> bool:
        """Wait until everything captured so far is written and, if asked, checked.

        Without background threads the queue is worked off right here, which makes
        tests and evaluation runs deterministic.
        """
        deadline = time.time() + timeout
        if not self._threads:
            while True:
                try:
                    job = self._queue.get_nowait()
                except queue.Empty:
                    break
                try:
                    self._extract(job)
                except Exception as error:
                    self._note("extraction", error)
                finally:
                    self._queue.task_done()
        while self._queue.unfinished_tasks and time.time() < deadline:
            time.sleep(0.05)
        if check:
            for graph in self.open_graphs():
                while time.time() < deadline:
                    before = graph.store.pending_checks(1000)
                    if not before:
                        break
                    report = self.check(graph, self._routing_of(graph.name), limit=50)
                    if report.errors or graph.store.pending_checks(1000) == before:
                        break
        return not self._queue.unfinished_tasks

    def in_background(self, work: Callable[[], object]) -> None:
        """Run something off the request path; inline if this service has no background threads."""

        def guarded() -> None:
            try:
                work()
            except Exception as error:
                self._note("background", error)

        if self._threads:
            threading.Thread(target=guarded, name="background", daemon=True).start()
        else:
            guarded()

    def close(self) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=3.0)
        with self._lock:
            for graph in self._graphs.values():
                graph.close()
            self._graphs.clear()

    def _note(self, where: str, error: Exception) -> None:
        self.last_error = f"{where}: {type(error).__name__}: {error}"
        self.counters[f"errors_{where}"] += 1
        log.warning("%s failed: %s", where, error, exc_info=not isinstance(error, (LlmError, ConfigError, LookupError)))


def graph_exists(name: str) -> bool:
    try:
        return (paths.graph_dir(name) / "ontology.yaml").is_file() or Path(paths.data_dir(name) / "graph.db").is_file()
    except ValueError:
        return False
