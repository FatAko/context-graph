"""Loading and validating everything a human maintains.

``load_graph_files`` either returns a complete, consistent set of files or
raises :class:`ConfigError` listing every problem with file, line and field.
The caller keeps its last valid state in the error case.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from .. import paths
from ..constants import ROOT_ID
from .ontology import AspectDef, EdgeDef, Ontology, TypeDef, read_ontology, split_view
from .problems import ConfigError, Problem
from .scaffold import Scaffold, ScaffoldNode, node_paths, read_scaffold
from .settings import (
    Behavior,
    GlobalConfig,
    GraphSettings,
    Models,
    RepoFile,
    load_global_config,
    read_repo_file,
    read_settings,
)
from .yamlfile import Located, load, parse

__all__ = [
    "AspectDef",
    "Behavior",
    "ConfigError",
    "EdgeDef",
    "GlobalConfig",
    "GraphFiles",
    "GraphSettings",
    "Models",
    "Ontology",
    "Problem",
    "RepoFile",
    "Scaffold",
    "ScaffoldNode",
    "TypeDef",
    "load_global_config",
    "load_graph_files",
    "read_repo_file",
    "split_view",
]

#: guide.md travels with every extraction; beyond roughly one page it gets expensive.
GUIDE_SOFT_LIMIT_CHARS = 4000


@dataclass(frozen=True)
class GraphFiles:
    """One validated, mutually consistent set of files for a graph."""

    scaffold: Scaffold
    ontology: Ontology
    settings: GraphSettings
    guide: str = ""
    sources: dict[str, str] | None = None
    fingerprint: str = ""
    warnings: tuple[str, ...] = ()

    def to_snapshot(self) -> dict:
        return {
            "scaffold": self.scaffold.to_snapshot(),
            "ontology": self.ontology.to_snapshot(),
            "behavior": self.settings.behavior.to_snapshot(),
            "provider": self.settings.provider,
            "guide": self.guide,
            "sources": self.sources or {},
            "fingerprint": self.fingerprint,
        }

    @classmethod
    def from_snapshot(cls, snapshot: dict) -> GraphFiles:
        return cls(
            scaffold=Scaffold.from_snapshot(snapshot["scaffold"]),
            ontology=Ontology.from_snapshot(snapshot["ontology"]),
            settings=GraphSettings(
                behavior=Behavior.from_snapshot(snapshot.get("behavior") or {}),
                provider=snapshot.get("provider"),
            ),
            guide=snapshot.get("guide") or "",
            sources=snapshot.get("sources") or {},
            fingerprint=snapshot.get("fingerprint") or "",
        )


def cross_check(
    scaffold: Scaffold, ontology: Ontology, scaffold_file: Located, ontology_file: Located
) -> list[Problem]:
    """References between scaffold.yaml and ontology.yaml must resolve in both directions."""
    problems: list[Problem] = []
    where = node_paths(scaffold_file)
    for node in scaffold.nodes.values():
        here = where.get(node.id, ("nodes",))
        definition = ontology.types.get(node.type)
        if definition is None:
            problems.append(scaffold_file.problem((*here, "type"), f"unknown type '{node.type}'"))
            continue
        if definition.parents and node.parent != ROOT_ID:
            parent = scaffold.nodes[node.parent]
            if parent.type not in definition.parents:
                problems.append(
                    scaffold_file.problem(
                        (*here, "type"),
                        f"type '{node.type}' must be below {' or '.join(definition.parents)}, "
                        f"but '{parent.id}' has type '{parent.type}'",
                    )
                )
    for definition in ontology.types.values():
        for index, anchor in enumerate(definition.anchor):
            if anchor not in scaffold.nodes:
                problems.append(
                    ontology_file.problem(
                        ("types", definition.id, "anchor", index), f"unknown scaffold id '{anchor}'"
                    )
                )
    return problems


def load_graph_files(
    graph: str, repo: RepoFile | None = None, config: GlobalConfig | None = None
) -> GraphFiles:
    """Load scaffold, ontology, settings and guide of a graph.

    Paths from the repository file win over the files in the graph folder;
    values in settings.yaml win over the defaults in config.yaml.
    """
    folder = paths.graph_dir(graph)
    config = config or load_global_config()
    scaffold_path = (repo.scaffold if repo else None) or folder / "scaffold.yaml"
    ontology_path = (repo.ontology if repo else None) or folder / "ontology.yaml"
    guide_path = (repo.guide if repo else None) or folder / "guide.md"
    settings_path = folder / "settings.yaml"

    scaffold_file = load(scaffold_path, "scaffold.yaml")
    ontology_file = load(ontology_path, "ontology.yaml")
    scaffold, problems = read_scaffold(scaffold_file)
    ontology, ontology_problems = read_ontology(ontology_file)
    problems += ontology_problems

    if settings_path.is_file():
        settings, settings_problems = read_settings(load(settings_path, "settings.yaml"), config.defaults)
        problems += settings_problems
    else:
        settings = GraphSettings(behavior=Behavior(**config.defaults))

    if scaffold is not None and ontology is not None:
        problems += cross_check(scaffold, ontology, scaffold_file, ontology_file)

    guide, warnings = "", []
    if guide_path.is_file():
        try:
            guide = guide_path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as error:
            problems.append(Problem("guide.md", 0, "", f"cannot read file: {error}"))
        if len(guide) > GUIDE_SOFT_LIMIT_CHARS:
            warnings.append(
                f"guide.md has {len(guide)} characters; it is sent with every extraction, "
                f"keep it under about {GUIDE_SOFT_LIMIT_CHARS}"
            )

    if problems or scaffold is None or ontology is None or settings is None:
        raise ConfigError(problems)

    sources = {
        "scaffold": str(scaffold_path),
        "ontology": str(ontology_path),
        "settings": str(settings_path) if settings_path.is_file() else "",
        "guide": str(guide_path) if guide_path.is_file() else "",
    }
    return GraphFiles(
        scaffold=scaffold,
        ontology=ontology,
        settings=settings,
        guide=guide,
        sources=sources,
        fingerprint=_fingerprint(sources, config),
        warnings=tuple(warnings),
    )


def _fingerprint(sources: dict[str, str], config: GlobalConfig) -> str:
    """Changes whenever a source file, its location or an inherited default changes."""
    digest = hashlib.sha256()
    for name in sorted(sources):
        digest.update(f"{name}\0{sources[name]}\0".encode())
        if sources[name]:
            try:
                digest.update(Path(sources[name]).read_bytes())
            except OSError:
                digest.update(b"<unreadable>")
    digest.update(repr(sorted(config.defaults.items())).encode())
    return digest.hexdigest()[:24]


def parse_text(text: str, file: str) -> Located:
    """Parse YAML from memory (templates, tests)."""
    return parse(text, file)
