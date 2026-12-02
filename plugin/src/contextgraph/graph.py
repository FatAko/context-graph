"""One open graph: its store, its validated files and the logic that works on them."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from . import paths
from .config import ConfigError, GlobalConfig, GraphFiles, Problem, RepoFile, load_graph_files
from .embedding import Embedder, EmbeddingUnavailable, section_text
from .focus import default_focus
from .model import Node
from .placement import Placer
from .store import GraphStore, SQLiteStore
from .structure import SyncReport, aspects_left_behind, check_against_data, sync_scaffold
from .writer import Writer

_FILES_KEY = "files"
#: Store metadata: the name of the model the stored vectors come from.
_EMBEDDER_KEY = "embedder"
#: Store metadata: the newest statement that had a vector when the model last changed. Up to it,
#: a statement without a vector lost it to the change; beyond it, it never had one.
_REEMBEDDED_KEY = "reembedded_through"
#: So many statements and sections are embedded and stored at a time.
_BATCH = 256


@dataclass(slots=True)
class ValidationReport:
    """What ``/context-graph validate`` shows: problems, warnings and placement drift."""

    problems: list[Problem] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    drift: list[tuple[Node, str]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


class Graph:
    def __init__(self, name: str, store: GraphStore, files: GraphFiles, embedder: Embedder | None):
        self.name = name
        self.store = store
        self.files = files
        self.embedder = embedder
        #: Problems of the last failed (re)load. While non-empty, ``files`` is the last valid state.
        self.load_problems: list[Problem] = []
        self.repo: RepoFile | None = None

    # --- opening and reloading -----------------------------------------------------

    @classmethod
    def open(
        cls,
        name: str,
        *,
        repo: RepoFile | None = None,
        embedder: Embedder | None = None,
        config: GlobalConfig | None = None,
        store: GraphStore | None = None,
    ) -> Graph:
        """Open a graph. Invalid files fall back to the last valid state, if there ever was one.

        The graph owns its store from here on, also one it was given: if opening fails for
        whatever reason, the store is closed and its file is free again.
        """
        store = store or SQLiteStore(paths.data_dir(name) / "graph.db")
        try:
            graph = cls._on(store, name, repo, embedder, config)
        except BaseException:
            store.close()
            raise
        graph.repo = repo
        graph._follow_embedder()
        return graph

    @classmethod
    def _on(
        cls, store: GraphStore, name: str, repo: RepoFile | None, embedder: Embedder | None, config: GlobalConfig | None
    ) -> Graph:
        """The graph on an open store, with the files on disk or - if those are invalid - the last valid ones."""
        try:
            files = _load(name, repo, config, store)
        except ConfigError as error:
            snapshot = store.get_meta(_FILES_KEY)
            if snapshot is None:
                raise
            graph = cls(name, store, GraphFiles.from_snapshot(json.loads(snapshot)), embedder)
            graph.load_problems = error.problems
            return graph
        graph = cls(name, store, files, embedder)
        graph._activate(files)
        return graph

    def reload(self, repo: RepoFile | None = None, config: GlobalConfig | None = None) -> SyncReport:
        """Load and validate the files again. On an error nothing changes and the error is raised."""
        repo = repo or self.repo
        try:
            files = _load(self.name, repo, config, self.store)
        except ConfigError as error:
            self.load_problems = error.problems
            raise
        self.repo = repo
        return self._activate(files)

    def _activate(self, files: GraphFiles) -> SyncReport:
        with self.store.transaction():
            report = sync_scaffold(files.scaffold, self.store)
            self.store.set_meta(_FILES_KEY, json.dumps(files.to_snapshot(), ensure_ascii=False))
        self.files = files
        self.load_problems = []
        return report

    def changed_on_disk(self, repo: RepoFile | None = None, config: GlobalConfig | None = None) -> bool:
        """True if the files differ from the active state (or cannot be loaded)."""
        try:
            return load_graph_files(self.name, repo or self.repo, config).fingerprint != self.files.fingerprint
        except ConfigError:
            return True

    def validate(self, repo: RepoFile | None = None, config: GlobalConfig | None = None) -> ValidationReport:
        """Check the files on disk against schema, each other and the data, without loading them."""
        try:
            files = load_graph_files(self.name, repo or self.repo, config)
        except ConfigError as error:
            return ValidationReport(problems=error.problems)
        problems = check_against_data(files, self.store)
        drift = [] if problems else Placer(self.store, files.ontology).drift()
        warnings = [*files.warnings, *aspects_left_behind(files, self.store)]
        return ValidationReport(problems=problems, warnings=warnings, drift=drift)

    def warnings(self) -> list[str]:
        """What is worth saying about the active files and the data, although nothing is wrong."""
        return [*self.files.warnings, *aspects_left_behind(self.files, self.store)]

    def close(self) -> None:
        self.store.close()

    # --- access ----------------------------------------------------------------------

    @property
    def ontology(self):
        return self.files.ontology

    @property
    def scaffold(self):
        return self.files.scaffold

    @property
    def behavior(self):
        return self.files.settings.behavior

    @property
    def writer(self) -> Writer:
        return Writer(self.store, self.ontology, self.behavior, self.embedder)

    @property
    def placer(self) -> Placer:
        return Placer(self.store, self.ontology)

    def default_focus(self) -> str:
        return default_focus(self.store, self.scaffold)

    def path(self, node_id: str, *, separator: str = " › ") -> str:
        """Display path of a node from the top, without the implicit root."""
        node = self.store.get_node(node_id)
        if node is None:
            return node_id
        names = [node.name, *(a.name for a in self.store.ancestors(node_id) if a.parent is not None)]
        return separator.join(reversed(names)) if node.parent is not None else node.name

    # --- vectors ---------------------------------------------------------------------

    def ensure_vectors(self) -> int:
        """Embed whatever has no vector of the model in use: what was written while the model
        was unavailable, and everything after the model changed. Returns how many were embedded.

        The service asks every open graph every few seconds. With nothing to do the answer
        costs two small queries; with work to do the store is held one batch at a time, and
        what is done stays done if the model goes away in the middle.

        An active statement that gets its first vector here is queued for the checker again:
        whoever looked at it before had nothing to compare it with by meaning. What only lost
        its vector to a change of the model was compared when it was written, and is not.
        """
        if self.embedder is None:
            return 0
        self._follow_embedder()
        embedded = 0
        while True:
            statements, sections = self.store.missing_vectors(_BATCH)
            texts = [s.text for s in statements] + [section_text(s.title, s.heading, s.text) for s in sections]
            if not texts:
                return embedded
            try:
                vectors = self.embedder.embed(texts)
            except EmbeddingUnavailable:
                return embedded
            compared_through = int(self.store.get_meta(_REEMBEDDED_KEY) or 0)
            with self.store.transaction():
                self.store.replace_vectors(
                    {statement.id: vector for statement, vector in zip(statements, vectors, strict=False)},
                    {section.id: vector for section, vector in zip(sections, vectors[len(statements) :], strict=True)},
                )
                for statement in statements:
                    if statement.active and statement.id > compared_through:
                        self.store.enqueue_check(statement.id)
            embedded += len(texts)

    def _follow_embedder(self) -> None:
        """Drop the vectors of another model than the one in use: they compare nothing.

        This needs the model's name only, so it happens as soon as a graph is opened - also
        while the model is still loading. From then on no reader meets a stale vector and
        no writer a vector of another size; ``ensure_vectors`` fills in the new ones.
        """
        if self.embedder is None or self.store.get_meta(_EMBEDDER_KEY) == self.embedder.name:
            return
        with self.store.transaction():
            compared_through = self.store.clear_vectors()
            self.store.set_meta(_EMBEDDER_KEY, self.embedder.name)
            self.store.set_meta(_REEMBEDDED_KEY, str(compared_through))


def _load(name: str, repo: RepoFile | None, config: GlobalConfig | None, store: GraphStore) -> GraphFiles:
    files = load_graph_files(name, repo, config)
    problems = check_against_data(files, store)
    if problems:
        raise ConfigError(problems)
    return files
