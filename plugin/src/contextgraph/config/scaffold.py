"""scaffold.yaml: the few fixed anchor nodes everything else hangs below."""

from __future__ import annotations

from dataclasses import dataclass

from ..constants import ROOT_ID
from .problems import Problem
from .yamlfile import Located, check_schema


@dataclass(frozen=True, slots=True)
class ScaffoldNode:
    id: str
    name: str
    type: str
    parent: str  # scaffold id, or ROOT_ID for top-level nodes
    aliases: tuple[str, ...] = ()
    description: str = ""


@dataclass(frozen=True)
class Scaffold:
    """Scaffold nodes in file order; parents always come before their children."""

    nodes: dict[str, ScaffoldNode]

    @property
    def roots(self) -> tuple[ScaffoldNode, ...]:
        return tuple(n for n in self.nodes.values() if n.parent == ROOT_ID)

    def depth(self, node_id: str) -> int:
        depth, current = 0, self.nodes.get(node_id)
        while current is not None and current.parent != ROOT_ID:
            depth += 1
            current = self.nodes.get(current.parent)
        return depth

    def to_snapshot(self) -> list[dict]:
        return [
            {
                "id": n.id,
                "name": n.name,
                "type": n.type,
                "parent": n.parent,
                "aliases": list(n.aliases),
                "description": n.description,
            }
            for n in self.nodes.values()
        ]

    @classmethod
    def from_snapshot(cls, snapshot: list[dict]) -> Scaffold:
        return cls(
            nodes={
                raw["id"]: ScaffoldNode(
                    id=raw["id"],
                    name=raw["name"],
                    type=raw["type"],
                    parent=raw["parent"],
                    aliases=tuple(raw.get("aliases") or ()),
                    description=raw.get("description") or "",
                )
                for raw in snapshot
            }
        )


def read_scaffold(located: Located) -> tuple[Scaffold | None, list[Problem]]:
    """Validate a parsed scaffold.yaml on its own and flatten the tree."""
    problems = check_schema(located, "scaffold")
    if problems:
        return None, problems
    nodes: dict[str, ScaffoldNode] = {}

    def walk(items: list[dict], path: tuple, parent: str) -> None:
        for index, raw in enumerate(items or []):
            here = (*path, index)
            node_id = raw["id"]
            if node_id == ROOT_ID:
                problems.append(located.problem((*here, "id"), f"'{ROOT_ID}' is reserved for the implicit root"))
            elif node_id in nodes:
                problems.append(located.problem((*here, "id"), f"duplicate id '{node_id}'"))
            else:
                nodes[node_id] = ScaffoldNode(
                    id=node_id,
                    name=raw["name"].strip(),
                    type=raw["type"],
                    parent=parent,
                    aliases=tuple(a.strip() for a in raw.get("aliases") or ()),
                    description=" ".join((raw.get("description") or "").split()),
                )
            walk(raw.get("children") or [], (*here, "children"), node_id)

    walk(located.data.get("nodes") or [], ("nodes",), ROOT_ID)
    if problems:
        return None, problems
    return Scaffold(nodes=nodes), []


def node_paths(located: Located) -> dict[str, tuple]:
    """Scaffold id -> YAML path of that node, for error messages of cross-file checks."""
    paths: dict[str, tuple] = {}

    def walk(items: list, path: tuple) -> None:
        for index, raw in enumerate(items or []):
            if isinstance(raw, dict):
                here = (*path, index)
                if isinstance(raw.get("id"), str):
                    paths.setdefault(raw["id"], here)
                walk(raw.get("children") or [], (*here, "children"))

    if isinstance(located.data, dict):
        walk(located.data.get("nodes") or [], ("nodes",))
    return paths
