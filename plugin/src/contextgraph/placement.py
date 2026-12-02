"""Recognizing the node a statement is about, and placing new nodes.

Recognition, in this order: scaffold or node id, an ``id_pattern`` hit, exact
name, alias. Only when nothing matches is a new node created, and where it goes
is decided here, never by the model:

1. A ``scaffold_only`` type is refused.
2. If the statement names a known parent whose type is in ``parents``, the node goes there.
3. Otherwise it goes below an ``anchor`` node; with several anchors the one closest
   to the focus wins, without a focus the first in the list.
4. If the type has ``parents`` but the node ended up below something else, it is
   marked ``unassigned`` so a human can re-hang it later.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import Ontology
from .config.ontology import TypeDef
from .constants import ROOT_ID
from .errors import Invalid
from .focus import common_ancestor_depth, tree_distance
from .model import Node
from .store import GraphStore
from .text import match_key, slugify

_MAX_NAME_CHARS = 80


@dataclass(frozen=True, slots=True)
class NodeRef:
    """How a statement refers to its node: names or ids from coarse to fine."""

    path: tuple[str, ...] = ()
    type: str | None = None
    parent: str | None = None

    @property
    def name(self) -> str:
        return self.path[-1] if self.path else ""


@dataclass(slots=True)
class Resolution:
    """The outcome of resolving a reference. Nothing has been written yet:
    ``node`` exists already, ``new`` is a node that ``Placer.commit`` will create."""

    node: Node | None = None
    new: Node | None = None
    rename: str | None = None
    error: str | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def type(self) -> str | None:
        target = self.node or self.new
        return target.type if target else None

    @property
    def created(self) -> bool:
        return self.new is not None


def fits_parent(definition: TypeDef, parent_type: str) -> bool:
    """A type without ``parents`` fits anywhere; otherwise the parent's type must be listed."""
    return not definition.parents or parent_type in definition.parents


class Placer:
    def __init__(self, store: GraphStore, ontology: Ontology):
        self.store = store
        self.ontology = ontology

    # --- recognition -----------------------------------------------------------

    def candidates(self, reference: str) -> tuple[list[Node], bool]:
        """Every node the text could mean, by the strongest rule that matches at all.

        The flag tells whether the match was by identifier (an id or an ``id_pattern``
        hit). Identifiers are unique in a graph; names are not.
        """
        text = reference.strip()
        if not text:
            return [], False
        direct = self.store.get_node(text) or self.store.get_node(text.lower())
        if direct is not None:
            return [direct], True
        for identifier in self.ontology.identifiers_in(text):
            by_id = self.store.get_node(slugify(identifier))
            if by_id is not None:
                return [by_id], True
            named = self.store.lookup([match_key(identifier)]).get(match_key(identifier))
            if named:
                return named, True
        found = self.store.find_nodes(name=text) or self.store.find_nodes(alias=text)
        return found or self._across_the_type_word(text), False

    def _across_the_type_word(self, text: str) -> list[Node]:
        """People add or leave out the kind of thing when they refer to it.

        "The Customs Engine service" is the service called "Customs Engine", and
        "Tracking" may well be the service called "Tracking Service". Either way the
        node has to be of that type - "the Checkout feature" is not the component
        called "Checkout".
        """
        words = text.split()
        if len(words) > 1 and words[-1].lower() in self.ontology.types:
            bare, type_id = " ".join(words[:-1]), words[-1].lower()
            found = self.store.find_nodes(name=bare, type=type_id) or self.store.find_nodes(alias=bare, type=type_id)
            if found:
                return found
        return [node for type_id in self.ontology.types for node in self.store.find_nodes(name=f"{text} {type_id}", type=type_id)]

    @staticmethod
    def _without_type_word(name: str, type_id: str) -> str:
        """The name a new node gets: "Portal login page story" is the story called
        "Portal login page". Only a type word in lower case is a description; capitalized
        it belongs to the name, and a service called "Tracking Service" keeps both words."""
        words = name.split()
        if len(words) > 1 and words[-1] == type_id:
            return " ".join(words[:-1])
        return name

    def recognize(
        self,
        reference: str,
        *,
        focus: str = ROOT_ID,
        below: Node | None = None,
        types: tuple[str, ...] = (),
    ) -> Node | None:
        """The one node a reference means, or None. Ambiguity is settled by structure:
        below the named ancestor, of an allowed type, then closest to the focus."""
        found, _ = self.candidates(reference)
        if types:
            found = [n for n in found if n.type in types]
        if below is not None:
            found = self._below(found, below) or found
        return self._closest(found, focus)

    def exact(self, reference: str, *, focus: str = ROOT_ID, types: tuple[str, ...] = ()) -> Node | None:
        """The node whose id, name or alias is exactly this text (no identifier search inside it)."""
        text = reference.strip()
        direct = self.store.get_node(text) or self.store.get_node(text.lower()) if text else None
        found = [direct] if direct else self.store.find_nodes(name=text) or self.store.find_nodes(alias=text)
        if types:
            found = [n for n in found if n.type in types]
        return self._closest(found, focus)

    def _below(self, nodes: list[Node], ancestor: Node) -> list[Node]:
        return [n for n in nodes if any(a.id == ancestor.id for a in self.store.ancestors(n.id))]

    def _closest(self, nodes: list[Node], focus: str) -> Node | None:
        if len(nodes) <= 1:
            return nodes[0] if nodes else None
        return min(nodes, key=lambda n: (tree_distance(self.store, n.id, focus), n.created_at, n.id))

    # --- resolution --------------------------------------------------------------

    def resolve(self, ref: NodeRef, *, focus: str = ROOT_ID, types: tuple[str, ...] = ()) -> Resolution:
        """Find the node of a statement or plan a new one in the right place.

        A statement that names no node belongs to the focus. This method never
        writes; ``commit`` carries a resolution out.
        """
        if not ref.name.strip():
            return Resolution(node=self.store.get_node(focus) or self.store.get_node(ROOT_ID))

        parent = self._named_parent(ref, focus)
        found, by_identifier = self.candidates(ref.name)
        if types:
            found = [n for n in found if n.type in types]
        if found and parent is not None and not by_identifier:
            inside = self._below(found, parent)
            if not inside and self._nests_below(ref.type or found[0].type, parent):
                # Same name, but explicitly located elsewhere ("the tests of the backend"):
                # that is another node, not the one we know.
                found = []
            else:
                found = inside or found
        existing = self._closest(found, focus)
        if existing is not None:
            return Resolution(node=existing, rename=self._fuller_name(existing, ref.name))
        return self._plan(ref, parent, focus, types)

    def commit(self, resolution: Resolution) -> Node:
        """Create the planned node, or complete the name of an existing one."""
        if resolution.new is not None:
            node = self.store.create_node(resolution.new)
            self.store.log(
                "node_created",
                {"node": node.id, "name": node.name, "type": node.type, "parent": node.parent, "unassigned": node.unassigned},
            )
            return node
        node = resolution.node
        if node is None:
            raise Invalid(resolution.error or "nothing to commit")
        if resolution.rename:
            return self.store.update_node(node.id, name=resolution.rename, aliases=[*node.aliases, node.name])
        return node

    def _named_parent(self, ref: NodeRef, focus: str) -> Node | None:
        """The parent a statement names: explicitly, or as the path element before the node.

        Earlier path elements only narrow down which node is meant.
        """
        if ref.parent:
            return self.recognize(ref.parent, focus=focus)
        if len(ref.path) < 2:
            return None
        context: Node | None = None
        for part in ref.path[:-2]:
            context = self.recognize(part, focus=focus, below=context) or context
        return self.recognize(ref.path[-2], focus=focus, below=context)

    def _nests_below(self, type_id: str, parent: Node) -> bool:
        definition = self.ontology.types.get(type_id)
        return definition is not None and bool(definition.parents) and parent.type in definition.parents

    def _fuller_name(self, node: Node, reference: str) -> str | None:
        """A node first seen as a bare identifier ("S2.1A") gets its full name once one appears."""
        identifiers = self.ontology.identifiers_in(reference)
        full = " ".join(reference.split())
        if (
            node.scaffold
            or not identifiers
            or match_key(node.name) != match_key(identifiers[0])
            or match_key(full) == match_key(node.name)
            or len(full) > _MAX_NAME_CHARS
        ):
            return None
        return full

    def _plan(self, ref: NodeRef, named_parent: Node | None, focus: str, types: tuple[str, ...]) -> Resolution:
        name = " ".join(ref.name.split())
        identifiers = self.ontology.identifiers_in(name)
        type_id, problem = self._type_for(ref.type, identifiers, types)
        if type_id is None:
            return Resolution(error=f"cannot create node '{name}': {problem}")
        definition = self.ontology.types[type_id]
        if definition.scaffold_only:
            return Resolution(
                error=f"cannot create node '{name}': type '{type_id}' is scaffold-only; "
                "nodes of this type are defined in scaffold.yaml"
            )
        if not identifiers:
            name = self._without_type_word(name, type_id)
        if len(name) > _MAX_NAME_CHARS:
            return Resolution(error=f"cannot create node '{name[:40]}…': a node name is a name, not a sentence")
        if named_parent is not None and self._nests_below(type_id, named_parent):
            parent = named_parent
        else:
            parent = self._anchor(definition, focus)
            if parent is None:
                return Resolution(error=f"cannot create node '{name}': no anchor for type '{type_id}' exists in the graph")
        notes: list[str] = []
        unassigned = not fits_parent(definition, parent.type)
        if unassigned:
            wanted = " or ".join(definition.parents)
            notes.append(f"'{name}' has no known parent of type {wanted}; parked below '{parent.name}' as unassigned")
        planned = Node(
            id=self._free_id(identifiers[0] if identifiers else name, parent.id),
            name=name,
            type=type_id,
            parent=parent.id,
            aliases=tuple(i for i in identifiers[:1] if match_key(i) != match_key(name)),
            unassigned=unassigned,
        )
        return Resolution(new=planned, notes=notes)

    def _type_for(
        self, proposed: str | None, identifiers: list[str], allowed: tuple[str, ...]
    ) -> tuple[str | None, str]:
        """The type of a new node: an unambiguous id pattern decides, else the proposal."""
        by_pattern = {t for identifier in identifiers[:1] for t in self.ontology.types_of_identifier(identifier)}
        if allowed:
            by_pattern &= set(allowed)
        if len(by_pattern) == 1:
            return next(iter(by_pattern)), ""
        proposed = (proposed or "").strip().lower() or None
        if proposed is None and len(allowed) == 1:
            proposed = allowed[0]
        if proposed is None:
            return None, "a new node needs a type"
        if proposed not in self.ontology.types:
            known = ", ".join(t.id for t in self.ontology.creatable_types)
            return None, f"unknown type '{proposed}' (known: {known})"
        if allowed and proposed not in allowed:
            return None, f"type '{proposed}' is not allowed here (allowed: {', '.join(allowed)})"
        return proposed, ""

    def _anchor(self, definition: TypeDef, focus: str) -> Node | None:
        anchors = [node for node in (self.store.get_node(a) for a in definition.anchor) if node is not None]
        if len(anchors) <= 1 or self.store.get_node(focus) is None:
            return anchors[0] if anchors else None
        # Closest to the focus = deepest common ancestor; the list order breaks ties.
        ranked = sorted(
            enumerate(anchors), key=lambda item: (-common_ancestor_depth(self.store, item[1].id, focus), item[0])
        )
        return ranked[0][1]

    def _free_id(self, label: str, parent_id: str) -> str:
        base = slugify(label)
        if self.store.get_node(base) is None:
            return base
        scoped = f"{parent_id}-{base}"[:64].rstrip("-")
        if self.store.get_node(scoped) is None:
            return scoped
        number = 2
        while self.store.get_node(f"{base[:60]}-{number}") is not None:
            number += 1
        return f"{base[:60]}-{number}"

    # --- drift (validation rule 8) ---------------------------------------------

    def drift(self) -> list[tuple[Node, str]]:
        """Nodes that the current rules would place elsewhere, with the reason.

        Nothing is moved automatically; ``/context-graph validate`` shows this list.
        """
        report: list[tuple[Node, str]] = []
        for node in self.store.nodes(scaffold=False):
            definition = self.ontology.types.get(node.type)
            parent = self.store.get_node(node.parent or ROOT_ID)
            if definition is None or parent is None:
                continue
            fits = fits_parent(definition, parent.type)
            if definition.parents and not fits and not node.unassigned:
                wanted = " or ".join(definition.parents)
                report.append((node, f"belongs below a node of type {wanted}, but sits below '{parent.name}' ({parent.type})"))
            elif definition.parents and fits and node.unassigned:
                report.append((node, f"is marked unassigned although its parent '{parent.name}' fits"))
            elif not definition.parents and parent.id not in definition.anchor:
                report.append((node, f"is anchored at {', '.join(definition.anchor)}, but sits below '{parent.name}'"))
        return report
