"""Bringing validated files and stored data together.

``check_against_data`` enforces that nothing data depends on can vanish from
the files; ``aspects_left_behind`` says which aspects statements still stand on
although the files no longer cover them; ``sync_scaffold`` makes the scaffold
nodes in the store match scaffold.yaml. Nodes created by statements are never
touched.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .config import GraphFiles, Problem, Scaffold
from .constants import ROOT_ID
from .model import Node
from .store import GraphStore
from .text import name_key


def check_against_data(files: GraphFiles, store: GraphStore) -> list[Problem]:
    """A type or scaffold id that data hangs on must not disappear from the files."""
    problems: list[Problem] = []
    in_use = Counter(node.type for node in store.nodes() if node.id != ROOT_ID)
    for type_id, count in sorted(in_use.items()):
        if type_id not in files.ontology.types:
            problems.append(
                Problem("ontology.yaml", 0, f"types.{type_id}", f"type is missing, but {count} node(s) have it")
            )
    for node in store.nodes(scaffold=True):
        if node.id == ROOT_ID or node.id in files.scaffold.nodes:
            continue
        below = [d for d in store.descendants(node.id) if d.id not in files.scaffold.nodes]
        own = [d for d in below if not d.scaffold]
        load = sum(store.node_load([node.id, *(d.id for d in below)]).values())
        if own or load:
            problems.append(
                Problem(
                    "scaffold.yaml",
                    0,
                    node.id,
                    f"scaffold node is missing, but {len(own)} node(s) and {load} statement(s) or document(s) hang on it",
                )
            )
    return problems


def aspects_left_behind(files: GraphFiles, store: GraphStore) -> list[str]:
    """Warnings for aspects that active statements stand on and the files no longer cover.

    A statement is covered if ontology.yaml declares its aspect, or if it was written as a
    free aspect and the graph still allows those. Removing or renaming an aspect is
    legitimate, so this is no problem that blocks a reload - but the statements stay
    active under a name nothing describes any more, and that must not happen silently.
    """
    free_allowed = files.settings.behavior.free_aspects != "reject"
    spelling: dict[str, str] = {}
    left: Counter[str] = Counter()
    for use in store.aspect_usage(except_aspects=files.ontology.aspects):
        name = spelling.setdefault(name_key(use.aspect), use.aspect)  # one aspect, whatever its views
        left[name] += (use.statements - use.free) if free_allowed else use.statements
    if free_allowed:
        what = "is no longer declared in ontology.yaml, but {} active statement(s) were written for it; they count as a free aspect now"
    else:
        what = "is not declared in ontology.yaml and free aspects are rejected, but {} active statement(s) use it"
    return [f"aspect '{name}' {what.format(count)}" for name, count in sorted(left.items()) if count]


@dataclass(slots=True)
class SyncReport:
    created: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    moved: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    adopted: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.created or self.updated or self.moved or self.removed or self.adopted)


def sync_scaffold(scaffold: Scaffold, store: GraphStore) -> SyncReport:
    """Create, rename, move and retire scaffold nodes so the store mirrors scaffold.yaml.

    The id is the stable key: a renamed node stays the same node and keeps
    everything attached to it. Call ``check_against_data`` first.
    """
    report = SyncReport()
    with store.transaction():
        for wanted in scaffold.nodes.values():
            current = store.get_node(wanted.id)
            if current is None:
                store.create_node(
                    Node(
                        id=wanted.id,
                        name=wanted.name,
                        type=wanted.type,
                        parent=wanted.parent,
                        aliases=wanted.aliases,
                        description=wanted.description,
                        scaffold=True,
                    )
                )
                report.created.append(wanted.id)
                continue
            if not current.scaffold:
                report.adopted.append(wanted.id)
            facts = (wanted.name, wanted.type, tuple(sorted(wanted.aliases)), wanted.description, True)
            if (current.name, current.type, tuple(sorted(current.aliases)), current.description, current.scaffold) != facts:
                store.update_node(
                    wanted.id,
                    name=wanted.name,
                    type=wanted.type,
                    aliases=wanted.aliases,
                    description=wanted.description,
                    scaffold=True,
                )
                if current.scaffold:
                    report.updated.append(wanted.id)
            if current.parent != wanted.parent:
                store.move_node(wanted.id, wanted.parent)
                report.moved.append(wanted.id)
            if current.unassigned:
                store.mark_unassigned(wanted.id, False)
        retired = [n for n in store.nodes(scaffold=True) if n.id != ROOT_ID and n.id not in scaffold.nodes]
        for node in sorted(retired, key=lambda n: -len(store.ancestors(n.id))):
            if store.remove_empty_node(node.id):
                report.removed.append(node.id)
            else:
                store.update_node(node.id, scaffold=False)
    return report
