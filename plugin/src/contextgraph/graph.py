"""One open graph: its store, its validated files and the logic that works on them."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from . import paths
from .config import ConfigError, GlobalConfig, GraphFiles, Problem, RepoFile, load_graph_files
from .constants import META_VECTORS_INCOMPLETE
from .embedding import Embedder, EmbeddingUnavailable, section_text
from .focus import default_focus
from .model import Node
from .placement import Placer
from .store import GraphStore, SQLiteStore
from .structure import SyncReport, aspects_left_behind, check_against_data, sync_scaffold
from .writer import Writer

_FILES_KEY = "files"
_EMBEDDER_KEY = "embedder"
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
        """Open a graph. Invalid files fall back to the last valid state, if there ever was one."""
        store = store or SQLiteStore(paths.data_dir(name) / "graph.db")
        try:
            files = _load(name, repo, config, store)
        except ConfigError as error:
            snapshot = store.get_meta(_FILES_KEY)
            if snapshot is None:
                store.close()
                raise
            graph = cls(name, store, GraphFiles.from_snapshot(json.loads(snapshot)), embedder)
            graph.load_problems = error.problems
            graph.repo = repo
            return graph
        graph = cls(name, store, files, embedder)
        graph.repo = repo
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
        """Embed whatever has no (current) vector: after the model changed, or after
        writes that happened while the model was unavailable. Returns how many were embedded."""
        if self.embedder is None:
            return 0
        model_changed = self.store.get_meta(_EMBEDDER_KEY) != self.embedder.name
        incomplete = self.store.get_meta(META_VECTORS_INCOMPLETE) == "1"
        statements = self.store.statements_for(None)
        if not model_changed:
            if not incomplete:
                return 0
            probe = np.zeros(self.embedder.dim, dtype=np.float32)
            have = self.store.similarities(probe, [s.id for s in statements])
            statements = [s for s in statements if s.id not in have]
        sections = [s for d in self.store.list_documents() for s in self.store.sections_of(d.key)]
        try:
            statement_vectors = self._embed([s.text for s in statements])
            section_vectors = self._embed([section_text(s.title, s.heading, s.text) for s in sections])
        except EmbeddingUnavailable:
            return 0
        self.store.replace_vectors(
            {s.id: v for s, v in zip(statements, statement_vectors, strict=True)},
            {s.id: v for s, v in zip(sections, section_vectors, strict=True)},
        )
        self.store.set_meta(_EMBEDDER_KEY, self.embedder.name)
        self.store.set_meta(META_VECTORS_INCOMPLETE, "0")
        return len(statements) + len(sections)

    def _embed(self, texts: list[str]) -> list[np.ndarray]:
        vectors: list[np.ndarray] = []
        for start in range(0, len(texts), _BATCH):
            vectors.extend(self.embedder.embed(texts[start : start + _BATCH]))
        return vectors


def _load(name: str, repo: RepoFile | None, config: GlobalConfig | None, store: GraphStore) -> GraphFiles:
    files = load_graph_files(name, repo, config)
    problems = check_against_data(files, store)
    if problems:
        raise ConfigError(problems)
    return files
