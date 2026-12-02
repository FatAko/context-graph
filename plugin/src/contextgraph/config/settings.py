"""config.yaml, settings.yaml and the repository file ``.contextgraph.yaml``."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .. import paths
from .problems import ConfigError, Problem
from .yamlfile import Located, check_schema, load

#: What config.yaml and settings.yaml accept; their schemas are held to these by a test.
PROVIDERS = ("auto", "subscription", "vertex")
FREE_ASPECTS = ("allow_marked", "reject")
FOCUS_MODES = ("soft", "hard")
DEFAULT_MODEL = "claude-haiku-5-5"


@dataclass(frozen=True, slots=True)
class Behavior:
    """How one graph behaves. ``settings.yaml`` overrides ``config.yaml`` defaults."""

    capture: bool = True
    free_aspects: str = "allow_marked"
    focus_mode: str = "soft"
    #: Calibrated on the development world: a work order can have twenty rules that apply
    #: at once, and all of them should arrive. Questions rarely get near this limit,
    #: because ``min_relevance`` cuts first.
    max_statements: int = 24
    min_relevance: float = 0.35

    def to_snapshot(self) -> dict:
        return {
            "capture": self.capture,
            "free_aspects": self.free_aspects,
            "focus_mode": self.focus_mode,
            "max_statements": self.max_statements,
            "min_relevance": self.min_relevance,
        }

    @classmethod
    def from_snapshot(cls, snapshot: dict) -> Behavior:
        return cls(**{key: snapshot[key] for key in cls.__dataclass_fields__ if key in snapshot})


@dataclass(frozen=True, slots=True)
class Models:
    extract: str = DEFAULT_MODEL
    check: str = DEFAULT_MODEL


@dataclass(frozen=True)
class GlobalConfig:
    provider: str = "auto"
    vertex_project: str = ""
    vertex_region: str = ""
    models: dict[str, Models] = field(default_factory=lambda: {"subscription": Models(), "vertex": Models()})
    defaults: dict = field(default_factory=dict)

    def models_for(self, provider: str) -> Models:
        return self.models.get(provider) or Models()


@dataclass(frozen=True, slots=True)
class GraphSettings:
    """settings.yaml of one graph, merged over the global defaults."""

    behavior: Behavior = Behavior()
    provider: str | None = None  # None: use the provider from config.yaml


@dataclass(frozen=True, slots=True)
class RepoFile:
    """``<repo>/.contextgraph.yaml``: which graph a repository uses and where shared files are."""

    path: Path
    graph: str
    focus: str | None = None
    scaffold: Path | None = None
    ontology: Path | None = None
    guide: Path | None = None


def _behavior_values(raw: dict) -> dict:
    values = {key: raw[key] for key in ("capture", "free_aspects", "focus_mode") if key in raw}
    injection = raw.get("injection") or {}
    for key in ("max_statements", "min_relevance"):
        if key in injection:
            values[key] = injection[key]
    return values


def read_global_config(located: Located) -> tuple[GlobalConfig | None, list[Problem]]:
    problems = check_schema(located, "config")
    if problems:
        return None, problems
    data = located.data
    vertex = data.get("vertex") or {}
    models = {
        provider: Models(
            extract=(raw or {}).get("extract") or DEFAULT_MODEL,
            check=(raw or {}).get("check") or DEFAULT_MODEL,
        )
        for provider in ("subscription", "vertex")
        for raw in [(data.get("models") or {}).get(provider)]
    }
    return (
        GlobalConfig(
            provider=data.get("provider", "auto"),
            vertex_project=vertex.get("project", ""),
            vertex_region=vertex.get("region", ""),
            models=models,
            defaults=_behavior_values(data.get("defaults") or {}),
        ),
        [],
    )


def load_global_config() -> GlobalConfig:
    """The global configuration; a missing file means defaults, an invalid one is an error."""
    path = paths.config_file()
    if not path.is_file():
        return GlobalConfig()
    config, problems = read_global_config(load(path, "config.yaml"))
    if config is None:
        raise ConfigError(problems)
    return config


def read_settings(located: Located, defaults: dict | None = None) -> tuple[GraphSettings | None, list[Problem]]:
    problems = check_schema(located, "settings")
    if problems:
        return None, problems
    values = {**(defaults or {}), **_behavior_values(located.data)}
    return GraphSettings(behavior=Behavior(**values), provider=located.data.get("provider")), []


def read_repo_file(path: Path) -> tuple[RepoFile | None, list[Problem]]:
    """Parse ``.contextgraph.yaml``. Paths in it are relative to the file and must stay below it."""
    located = load(path, paths.REPO_FILE)
    problems = check_schema(located, "repo")
    if problems:
        return None, problems
    data, base = located.data, path.parent.resolve()

    def shared(key: str) -> Path | None:
        if key not in data:
            return None
        target = (base / data[key]).resolve()
        if base != target and base not in target.parents:
            problems.append(located.problem((key,), "path must stay inside the repository"))
            return None
        if not target.is_file():
            problems.append(located.problem((key,), f"file not found: {data[key]}"))
            return None
        return target

    repo = RepoFile(
        path=path,
        graph=data["graph"],
        focus=data.get("focus"),
        scaffold=shared("scaffold"),
        ontology=shared("ontology"),
        guide=shared("guide"),
    )
    return (None, problems) if problems else (repo, [])
