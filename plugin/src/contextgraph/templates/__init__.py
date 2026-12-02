"""Graph templates: a starting set of files copied by ``/context-graph new``."""

from __future__ import annotations

import json
from importlib import resources

from .. import paths
from ..errors import Invalid
from ..text import slugify

DEFAULT_TEMPLATE = "software"
TEMPLATE_FILES = ("settings.yaml", "scaffold.yaml", "ontology.yaml", "guide.md")


class GraphExists(Invalid):
    """A graph of this name is there already; nothing was written."""


def list_templates() -> list[str]:
    root = resources.files(__name__)
    return sorted(
        entry.name for entry in root.iterdir() if entry.is_dir() and entry.joinpath("ontology.yaml").is_file()
    )


def template_text(template: str, file: str, graph: str) -> str:
    """One template file with the graph's id and title filled in."""
    source = resources.files(__name__).joinpath(template, file)
    text = source.read_text(encoding="utf-8")
    return text.replace("{{id}}", slugify(graph, fallback_prefix="project")).replace("{{title}}", json.dumps(graph))


def create_graph(name: str, template: str = DEFAULT_TEMPLATE) -> list[str]:
    """Create ``graphs/<name>/`` from a template. Existing graphs are never overwritten."""
    if template not in list_templates():
        raise Invalid(f"unknown template '{template}' (available: {', '.join(list_templates())})")
    folder = paths.graph_dir(name)
    if folder.exists() and any(folder.iterdir()):
        raise GraphExists(f"graph '{name}' already exists")
    (folder / "data").mkdir(parents=True, exist_ok=True)
    written = []
    for file in TEMPLATE_FILES:
        (folder / file).write_text(template_text(template, file, name), encoding="utf-8")
        written.append(file)
    return written
