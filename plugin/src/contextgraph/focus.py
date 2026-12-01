"""The focus: one start node per session and the subgraph it selects.

The subgraph of a focus has three parts:

1. the chain upward - every ancestor up to the root; rules there apply to the focus too,
2. the subtree downward - every descendant of the focus,
3. direct links - nodes one edge away from the focus or its subtree, in either direction.

It is the candidate set for reading, never the output: ranking decides what is
actually injected.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import Scaffold
from .constants import ROOT_ID
from .store import GraphStore


@dataclass(frozen=True)
class FocusScope:
    focus: str
    #: The focus itself and its ancestors, nearest first, ending with the root.
    chain: tuple[str, ...]
    #: Descendants of the focus.
    subtree: frozenset[str] = frozenset()
    #: Nodes one edge away from the focus or its subtree.
    linked: frozenset[str] = frozenset()
    #: True if the scope covers the whole graph; then no restriction is needed.
    everything: bool = False
    _depth: dict[str, int] = field(default_factory=dict, compare=False, repr=False)

    @property
    def nodes(self) -> frozenset[str]:
        return frozenset(self.chain) | self.subtree | self.linked

    def __contains__(self, node_id: object) -> bool:
        return self.everything or node_id in self.subtree or node_id in self.linked or node_id in self.chain

    def chain_distance(self, node_id: str) -> int | None:
        """0 for the focus, 1 for its parent ...; None if the node is not on the chain."""
        return self._depth.get(node_id)


def default_focus(store: GraphStore, scaffold: Scaffold | None = None) -> str:
    """Where a session without a focus stands: the single top node if there is one, else the root."""
    tops = [node.id for node in scaffold.roots] if scaffold is not None else [n.id for n in store.children(ROOT_ID)]
    if len(tops) == 1 and store.get_node(tops[0]) is not None:
        return tops[0]
    return ROOT_ID


def focus_scope(store: GraphStore, focus: str) -> FocusScope:
    """The subgraph of a focus node. An unknown focus falls back to the root."""
    node = store.get_node(focus)
    if node is None:
        focus = ROOT_ID
    chain = (focus, *(ancestor.id for ancestor in store.ancestors(focus)))
    depth = {node_id: distance for distance, node_id in enumerate(chain)}
    if focus == ROOT_ID:
        return FocusScope(focus=focus, chain=chain, everything=True, _depth=depth)
    subtree = frozenset(n.id for n in store.descendants(focus))
    # chain[index] is the chain member directly below ``ancestor``; any other child lies outside.
    nodes_beside_chain = any(
        child.id != chain[index] for index, ancestor in enumerate(chain[1:]) for child in store.children(ancestor)
    )
    if not nodes_beside_chain:
        # Nothing exists beside the chain: the focus spans the whole graph.
        return FocusScope(focus=focus, chain=chain, subtree=subtree, everything=True, _depth=depth)
    inside = subtree | {focus}
    linked = set()
    for edge in store.edges_of(inside):
        for end in (edge.source, edge.target):
            if end not in inside and end not in depth:
                linked.add(end)
    return FocusScope(focus=focus, chain=chain, subtree=subtree, linked=frozenset(linked), _depth=depth)


def tree_distance(store: GraphStore, a: str, b: str) -> int:
    """Edges between two nodes over the hierarchy (via their nearest common ancestor)."""
    chain_a = [a, *(n.id for n in store.ancestors(a))]
    chain_b = [b, *(n.id for n in store.ancestors(b))]
    position_b = {node_id: index for index, node_id in enumerate(chain_b)}
    for index, node_id in enumerate(chain_a):
        if node_id in position_b:
            return index + position_b[node_id]
    return len(chain_a) + len(chain_b)


def common_ancestor_depth(store: GraphStore, a: str, b: str) -> int:
    """Depth (root = 0) of the nearest common ancestor of two nodes; a node counts as its own ancestor."""
    chain_a = [a, *(n.id for n in store.ancestors(a))]
    members_b = {b, *(n.id for n in store.ancestors(b))}
    for index, node_id in enumerate(chain_a):
        if node_id in members_b:
            return len(chain_a) - 1 - index
    return 0
