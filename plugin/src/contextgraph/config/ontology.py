"""ontology.yaml: which node types, aspects and edges may exist."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import cached_property

from ..constants import LIFECYCLE_STATES, ROOT_TYPE
from ..model import Statement, StatementDraft
from ..text import name_key, norm, norm_value
from .problems import Problem
from .yamlfile import Located, check_schema

_VIEW = re.compile(r"^(.*?)\s*\(([^()]+)\)\s*$")


@dataclass(frozen=True, slots=True)
class TypeDef:
    id: str
    description: str
    scaffold_only: bool = False
    anchor: tuple[str, ...] = ()
    parents: tuple[str, ...] = ()
    id_pattern: str | None = None
    use_when: str = ""
    not_when: str = ""
    examples: tuple[str, ...] = ()
    glossary: bool = False


@dataclass(frozen=True, slots=True)
class AspectDef:
    name: str
    description: str
    cardinality: str
    value_type: str = "text"
    views: tuple[str, ...] = ()
    applies_to: tuple[str, ...] = ()
    edge: str | None = None
    target: tuple[str, ...] = ()
    protected: bool = False
    #: What a statement on this aspect is, whoever wrote it. None: what each statement says.
    kind: str | None = None
    #: The work these statements matter to. Empty: the one activity each statement names.
    activities: tuple[str, ...] = ()

    def applies(self, node_type: str) -> bool:
        return not self.applies_to or node_type in self.applies_to

    def view(self, name: str) -> str | None:
        """The declared spelling of a view, or None if it is not allowed."""
        wanted = norm(name)
        return next((v for v in self.views if norm(v) == wanted), None)


@dataclass(frozen=True, slots=True)
class EdgeDef:
    id: str
    description: str
    reverse: str


def split_view(label: str) -> tuple[str, str]:
    """``"Status (Jira)"`` -> ``("Status", "Jira")``; no parentheses -> ``(label, "")``."""
    match = _VIEW.match(label.strip())
    if match and match.group(1).strip():
        return match.group(1).strip(), match.group(2).strip()
    return label.strip(), ""


@dataclass(frozen=True)
class Ontology:
    types: dict[str, TypeDef]
    aspects: dict[str, AspectDef] = field(default_factory=dict)
    edges: dict[str, EdgeDef] = field(default_factory=dict)
    lifecycle: dict[str, tuple[str, ...]] = field(default_factory=dict)

    # --- aspects ---------------------------------------------------------

    @cached_property
    def _aspects_by_key(self) -> dict[str, AspectDef]:
        return {norm(name): definition for name, definition in self.aspects.items()}

    def aspect(self, name: str) -> AspectDef | None:
        """Look an aspect up by name, ignoring case and punctuation."""
        return self._aspects_by_key.get(name_key(name))

    # --- what the aspect of a statement is today -------------------------
    #
    # A statement stores what was said. What its aspect *is* - declared or free, one value
    # or many - is the ontology's to say, and the ontology changes: these are asked at the
    # time of use. The copies a statement got when it was written only speak for an
    # aspect that is not declared (any more).

    def is_free(self, statement: Statement | StatementDraft) -> bool:
        """True if this ontology does not declare the statement's aspect."""
        return self.aspect(statement.aspect) is None

    def cardinality_of(self, statement: Statement | StatementDraft) -> str:
        """``single`` or ``multi`` for the statement's aspect."""
        definition = self.aspect(statement.aspect)
        return definition.cardinality if definition else statement.cardinality

    def kind_of(self, statement: Statement | StatementDraft) -> str:
        """rule, decision, fact or preference: what the aspect declares, else what the statement says."""
        definition = self.aspect(statement.aspect)
        return definition.kind if definition and definition.kind else statement.kind

    def activities_of(self, statement: Statement | StatementDraft) -> tuple[str, ...]:
        """The work a statement matters to: what the aspect declares, else the one activity the statement names."""
        definition = self.aspect(statement.aspect)
        return definition.activities if definition and definition.activities else (statement.activity,)

    # --- lifecycle -------------------------------------------------------

    @cached_property
    def _lifecycle_by_word(self) -> dict[str, str]:
        words: dict[str, str] = {}
        for state in LIFECYCLE_STATES:
            words[norm_value(state)] = state
            for synonym in self.lifecycle.get(state, ()):
                words[norm_value(synonym)] = state
        return words

    def lifecycle_state(self, value: str) -> str | None:
        """The built-in state a raw status value stands for, used for comparison only."""
        return self._lifecycle_by_word.get(norm_value(value))

    # --- identifiers -----------------------------------------------------

    @cached_property
    def _id_patterns(self) -> tuple[tuple[str, re.Pattern[str]], ...]:
        return tuple((t.id, re.compile(t.id_pattern)) for t in self.types.values() if t.id_pattern)

    @cached_property
    def _id_scanner(self) -> re.Pattern[str] | None:
        if not self._id_patterns:
            return None
        union = "|".join(f"(?:{pattern.pattern})" for _, pattern in self._id_patterns)
        return re.compile(rf"(?<![A-Za-z0-9_])(?:{union})(?![A-Za-z0-9_])")

    def types_of_identifier(self, token: str) -> list[str]:
        """Types whose ``id_pattern`` matches the whole token."""
        return [type_id for type_id, pattern in self._id_patterns if pattern.fullmatch(token)]

    def identifiers_in(self, text: str) -> list[str]:
        """Every substring of ``text`` that is an identifier of some type, in order."""
        scanner = self._id_scanner
        if scanner is None or not text:
            return []
        seen: dict[str, None] = {}
        for match in scanner.finditer(text):
            if match.group(0):
                seen.setdefault(match.group(0))
        return list(seen)

    # --- types -----------------------------------------------------------

    @cached_property
    def glossary_types(self) -> frozenset[str]:
        return frozenset(t.id for t in self.types.values() if t.glossary)

    @cached_property
    def creatable_types(self) -> tuple[TypeDef, ...]:
        """Types an agent or the extraction may create."""
        return tuple(t for t in self.types.values() if not t.scaffold_only)

    def to_snapshot(self) -> dict:
        return {
            "types": {
                t.id: {
                    "description": t.description,
                    "scaffold_only": t.scaffold_only,
                    "anchor": list(t.anchor),
                    "parents": list(t.parents),
                    "id_pattern": t.id_pattern,
                    "use_when": t.use_when,
                    "not_when": t.not_when,
                    "examples": list(t.examples),
                    "glossary": t.glossary,
                }
                for t in self.types.values()
            },
            "aspects": {
                a.name: {
                    "description": a.description,
                    "cardinality": a.cardinality,
                    "value_type": a.value_type,
                    "views": list(a.views),
                    "applies_to": list(a.applies_to),
                    "edge": a.edge,
                    "target": list(a.target),
                    "protected": a.protected,
                    "kind": a.kind,
                    "activities": list(a.activities),
                }
                for a in self.aspects.values()
            },
            "edges": {e.id: {"description": e.description, "reverse": e.reverse} for e in self.edges.values()},
            "lifecycle": {state: list(words) for state, words in self.lifecycle.items()},
        }

    @classmethod
    def from_snapshot(cls, snapshot: dict) -> Ontology:
        return _build(snapshot)


def _build(data: dict) -> Ontology:
    types = {
        type_id: TypeDef(
            id=type_id,
            description=raw.get("description", ""),
            scaffold_only=bool(raw.get("scaffold_only", False)),
            anchor=tuple(raw.get("anchor") or ()),
            parents=tuple(raw.get("parents") or ()),
            id_pattern=raw.get("id_pattern") or None,
            use_when=raw.get("use_when") or "",
            not_when=raw.get("not_when") or "",
            examples=tuple(raw.get("examples") or ()),
            glossary=bool(raw.get("glossary", False)),
        )
        for type_id, raw in (data.get("types") or {}).items()
    }
    aspects = {
        name: AspectDef(
            name=name,
            description=raw.get("description", ""),
            cardinality=raw.get("cardinality", "multi"),
            value_type=raw.get("value_type") or "text",
            views=tuple(raw.get("views") or ()),
            applies_to=tuple(raw.get("applies_to") or ()),
            edge=raw.get("edge") or None,
            target=tuple(raw.get("target") or ()),
            protected=bool(raw.get("protected", False)),
            kind=raw.get("kind") or None,
            activities=tuple(raw.get("activities") or ()),
        )
        for name, raw in (data.get("aspects") or {}).items()
    }
    edges = {
        edge_id: EdgeDef(id=edge_id, description=raw.get("description", ""), reverse=raw.get("reverse", ""))
        for edge_id, raw in (data.get("edges") or {}).items()
    }
    lifecycle = {state: tuple(words or ()) for state, words in (data.get("lifecycle") or {}).items()}
    return Ontology(types=types, aspects=aspects, edges=edges, lifecycle=lifecycle)


def read_ontology(located: Located) -> tuple[Ontology | None, list[Problem]]:
    """Validate a parsed ontology.yaml on its own (references into the scaffold come later)."""
    problems = check_schema(located, "ontology")
    if problems:
        return None, problems
    data = located.data
    types: dict = data.get("types") or {}
    aspects: dict = data.get("aspects") or {}
    edges: dict = data.get("edges") or {}

    def unknown_types(path: tuple, names: list[str]) -> None:
        for index, name in enumerate(names or []):
            if name not in types:
                problems.append(located.problem((*path, index), f"unknown type '{name}'"))

    for type_id, raw in types.items():
        base = ("types", type_id)
        if type_id == ROOT_TYPE:
            problems.append(located.problem(base, f"'{ROOT_TYPE}' is reserved for the implicit root"))
        if not raw.get("scaffold_only") and not raw.get("anchor"):
            problems.append(located.problem(base, "needs 'scaffold_only: true' or an 'anchor'"))
        if raw.get("scaffold_only") and raw.get("anchor"):
            problems.append(located.problem((*base, "anchor"), "a scaffold_only type cannot have an anchor"))
        unknown_types((*base, "parents"), raw.get("parents"))
        pattern = raw.get("id_pattern")
        if pattern:
            try:
                compiled = re.compile(pattern)
            except re.error as error:
                problems.append(located.problem((*base, "id_pattern"), f"invalid regular expression: {error}"))
            else:
                if compiled.fullmatch(""):
                    problems.append(located.problem((*base, "id_pattern"), "must not match the empty string"))

    seen_aspects: dict[str, str] = {}
    for name, raw in aspects.items():
        base = ("aspects", name)
        key = norm(name)
        if not key:
            problems.append(located.problem(base, "aspect name needs at least one letter or digit"))
        elif key in seen_aspects:
            problems.append(located.problem(base, f"duplicate aspect name (same as '{seen_aspects[key]}' ignoring case)"))
        else:
            seen_aspects[key] = name
        unknown_types((*base, "applies_to"), raw.get("applies_to"))
        unknown_types((*base, "target"), raw.get("target"))
        is_reference = raw.get("value_type") == "reference"
        if is_reference:
            for required in ("edge", "target"):
                if not raw.get(required):
                    problems.append(located.problem(base, f"value_type 'reference' needs '{required}'"))
        else:
            for forbidden in ("edge", "target"):
                if raw.get(forbidden):
                    problems.append(located.problem((*base, forbidden), "only allowed with value_type 'reference'"))
        if raw.get("edge") and raw["edge"] not in edges:
            problems.append(located.problem((*base, "edge"), f"unknown edge '{raw['edge']}'"))
        views = raw.get("views") or []
        view_keys = [norm(v) for v in views]
        for index, view_key in enumerate(view_keys):
            if view_key in view_keys[:index]:
                problems.append(located.problem((*base, "views", index), f"duplicate view '{views[index]}'"))
        activities = raw.get("activities") or []
        for index, activity in enumerate(activities):
            if activity in activities[:index]:
                problems.append(located.problem((*base, "activities", index), f"duplicate activity '{activity}'"))

    words: dict[str, str] = {norm_value(state): state for state in LIFECYCLE_STATES}
    for state, synonyms in (data.get("lifecycle") or {}).items():
        for index, synonym in enumerate(synonyms or []):
            key = norm_value(synonym)
            owner = words.get(key)
            if owner and owner != state:
                problems.append(
                    located.problem(("lifecycle", state, index), f"'{synonym}' already means state '{owner}'")
                )
            words[key] = state

    if problems:
        return None, problems
    return _build(data), []
