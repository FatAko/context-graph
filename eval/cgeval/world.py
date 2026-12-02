"""A synthetic world with known truth, generated deterministically from a seed.

A world is a fictional project: its scaffold and ontology, the nodes that
exist, and about 250 statements in the order a team would make them - among
them, on purpose, duplicates, explicit changes, contradictions and things
mentioned without their parent. Questions and work orders with expected
answers come with it.

The truth is structured. Turning it into colloquial language is a separate
step (``formulate``), done by a stronger model than the one that extracts.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .catalog import (
    CATALOG,
    PERSON,
    RECORD,
    ROOT,
    TERM,
    THEMES,
    TOOL,
    UNIT,
    WORK1,
    WORK2,
    WORK3,
    AspectSpec,
    Theme,
)

N_DUPLICATES = 22
N_SUPERSESSIONS = 18
N_CONTRADICTIONS = 16
N_IMPLICIT = 16
N_QUESTIONS = 60
N_WORK_ORDERS = 30
RULE_KINDS = ("rule", "preference")
#: A command matters during the activity it serves, not during "operations" in general.
VIEW_ACTIVITY = {("Command", "Build"): "code", ("Command", "Test"): "test", ("Command", "Deploy"): "operations"}


def slug(text: str) -> str:
    return "".join(ch if ch.isalnum() else "-" for ch in text.lower()).strip("-").replace("--", "-")


@dataclass
class TruthNode:
    key: str
    name: str
    role: str
    type: str
    parent: str | None  # key of the truth parent; None: directly below its area (or the root itself)
    identifier: str = ""
    #: Introduced without naming its parent: expected below the anchor and marked unassigned.
    orphan: bool = False


@dataclass
class TruthStatement:
    id: int
    node: str
    aspect: str  # label in this world's ontology, with view: "Naming (Functions)"
    value: str
    kind: str
    activity: str
    cardinality: str
    role: str = "base"  # base | duplicate | supersede | contradict
    ref: int | None = None  # the earlier statement this one repeats, replaces or contradicts
    revision: bool = False
    state: bool = False
    author: str = ""
    focus: str | None = None  # node the speaker's session is focused on
    implicit: bool = False  # the utterance does not name the node: it is the focus
    introduce: bool = False  # first mention of the node: say where it belongs (unless it is an orphan)
    target: str | None = None  # node key a reference value points to
    utterance: str = ""

    @property
    def slot(self) -> tuple[str, str]:
        return (self.node, self.aspect.lower())


@dataclass
class Question:
    id: int
    statement: int  # truth statement that answers it
    text: str = ""


@dataclass
class WorkOrder:
    id: int
    unit: str
    activity: str
    with_focus: bool
    #: Groups of truth statement ids; a group is satisfied if any of its members is injected
    #: (a contradicted rule and its rival form one group).
    expected: list[list[int]] = field(default_factory=list)
    text: str = ""


@dataclass
class World:
    name: str
    theme: str
    seed: int
    scaffold_yaml: str
    ontology_yaml: str
    guide: str
    nodes: dict[str, TruthNode]
    statements: list[TruthStatement]
    questions: list[Question]
    work_orders: list[WorkOrder]

    def statement(self, statement_id: int) -> TruthStatement:
        return self.statements[statement_id]

    def node_path(self, key: str) -> list[TruthNode]:
        path, current = [], self.nodes.get(key)
        while current is not None:
            path.append(current)
            current = self.nodes.get(current.parent) if current.parent else None
        return list(reversed(path))

    def save(self, path: Path) -> None:
        data = asdict(self)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> World:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            name=data["name"],
            theme=data["theme"],
            seed=data["seed"],
            scaffold_yaml=data["scaffold_yaml"],
            ontology_yaml=data["ontology_yaml"],
            guide=data["guide"],
            nodes={k: TruthNode(**v) for k, v in data["nodes"].items()},
            statements=[TruthStatement(**s) for s in data["statements"]],
            questions=[Question(**q) for q in data["questions"]],
            work_orders=[WorkOrder(**w) for w in data["work_orders"]],
        )


# --- files ---------------------------------------------------------------------------


def _yaml_list(items) -> str:
    return "[" + ", ".join(items) + "]"


def scaffold_yaml(theme: Theme) -> str:
    root_type = theme.types[ROOT][0]
    lines = [
        "version: 1",
        "nodes:",
        f"  - id: {slug(theme.project)}",
        f"    name: {theme.project}",
        f"    type: {root_type}",
        f"    aliases: {_yaml_list(theme.project_aliases)}",
        "    children:",
    ]
    lines += [f"      - {{id: {area_id}, name: {name}, type: area}}" for area_id, name in theme.areas.values()]
    return "\n".join(lines) + "\n"


def ontology_yaml(theme: Theme) -> str:
    def type_id(role: str) -> str:
        return theme.types[role][0]

    def roles(names) -> str:
        return _yaml_list(type_id(role) for role in names)

    lines = ["version: 1", "", "types:"]
    lines += [f"  {type_id(ROOT)}:", f"    description: {json.dumps(theme.types[ROOT][1])}", "    scaffold_only: true"]
    lines += ["  area:", "    description: Organizing node of the scaffold.", "    scaffold_only: true"]
    placement = {
        UNIT: (theme.areas[UNIT][0], [type_id(UNIT), "area"]),
        WORK1: (theme.areas[WORK1][0], []),
        WORK2: (theme.areas[WORK1][0], [type_id(WORK1)]),
        WORK3: (theme.areas[WORK1][0], [type_id(WORK2)]),
        PERSON: (theme.areas[PERSON][0], []),
        RECORD: (theme.areas[RECORD][0], []),
        TERM: (theme.areas[TERM][0], []),
        TOOL: (theme.areas[TOOL][0], []),
    }
    for role, (anchor, parents) in placement.items():
        identifier, description, pattern = theme.types[role]
        lines += [f"  {identifier}:", f"    description: {json.dumps(description)}", f"    anchor: [{anchor}]"]
        if parents:
            lines.append(f"    parents: {_yaml_list(parents)}")
        if pattern:
            lines.append(f'    id_pattern: "{pattern.replace(chr(92), chr(92) * 2)}"')
        if role == TERM:
            lines.append("    glossary: true")
    lines += ["", "aspects:"]
    edges: dict[str, None] = {}
    for catalog_name, name in theme.aspects.items():
        spec = CATALOG[catalog_name]
        lines += [f"  {name}:", f"    description: {json.dumps(spec.description)}", f"    cardinality: {spec.cardinality}"]
        if spec.value_type != "text":
            lines.append(f"    value_type: {spec.value_type}")
        views = theme.status_views if catalog_name == "Status" else tuple(spec.views)
        if views:
            lines.append(f"    views: {_yaml_list(views)}")
        lines.append(f"    applies_to: {roles(spec.on)}")
        if spec.edge:
            lines += [f"    edge: {spec.edge}", f"    target: {roles(spec.target)}"]
            edges.setdefault(spec.edge)
    descriptions = {
        "OWNED_BY": ("is owned by", "owns"),
        "DEPENDS_ON": ("depends on", "is needed by"),
        "USES": ("uses", "is used by"),
        "AFFECTS": ("affects", "is affected by"),
    }
    lines += ["", "edges:"]
    lines += [f'  {e}: {{description: "{descriptions[e][0]}", reverse: "{descriptions[e][1]}"}}' for e in edges]
    lines += ["", "lifecycle:", "  done: [finished, completed, closed, shipped]", "  in_progress: [started, underway, wip]"]
    return "\n".join(lines) + "\n"


def guide(theme: Theme) -> str:
    unit, work1, work2, work3 = (theme.types[r][0] for r in (UNIT, WORK1, WORK2, WORK3))
    return (
        f"- A rule for the whole of {theme.project} belongs to the {theme.types[ROOT][0]} node; a rule for one "
        f"{unit} belongs to that {unit}.\n"
        f"- Work is planned as {work1} > {work2} > {work3}. Name the parent when something new is mentioned with it.\n"
        "- People are referred to by their full name where it is known.\n"
    )


# --- generation ----------------------------------------------------------------------


class _Builder:
    def __init__(self, theme: Theme, seed: int):
        self.theme = theme
        self.rng = random.Random(seed)
        self.nodes: dict[str, TruthNode] = {}
        self.statements: list[TruthStatement] = []
        self._single_slots: set[tuple[str, str]] = set()
        self.label = theme.aspects  # catalog name -> name in this world

    # nodes

    def node(self, name: str, role: str, parent: str | None = None, identifier: str = "", orphan: bool = False) -> str:
        key = slug(identifier or name)
        full = f"{identifier} {name}" if identifier else name
        self.nodes[key] = TruthNode(key, full, role, self.theme.types[role][0], parent, identifier, orphan)
        return key

    def build_nodes(self) -> None:
        theme = self.theme
        self.root = self.node(theme.project, ROOT)
        self.units = [self.node(name, UNIT, self.root) for name in theme.units]
        self.subunits = [self.node(name, UNIT, slug(parent)) for name, parent in theme.subunits]
        self.people = [self.node(name, PERSON, self.root) for name in theme.people]
        self.tools = [self.node(name, TOOL, self.root) for name in theme.tools]
        self.work1 = [self.node(name, WORK1, self.root) for name in theme.work1]
        self.work2, self.work3 = [], []
        start = self.rng.choice(theme.work2_numbers)
        for index, title in enumerate(theme.work2):
            orphan = index >= len(theme.work2) - 2
            parent = None if orphan else self.work1[index % len(self.work1)]
            self.work2.append(self.node(title, WORK2, parent, theme.work2_id.format(n=start + index), orphan))
        for index, title in enumerate(theme.work3):
            orphan = index >= len(theme.work3) - 2
            parent = None if orphan else self.work2[index % (len(self.work2) - 2)]
            self.work3.append(self.node(title, WORK3, parent, orphan=orphan))
        first = self.rng.choice(theme.record_numbers)
        self.records = [
            self.node(title, RECORD, self.root, theme.record_id.format(n=first + index))
            for index, title in enumerate(theme.records)
        ]
        self.terms = [self.node(term, TERM, self.root) for term, _ in theme.terms]

    # statements

    def has(self, catalog_name: str) -> bool:
        return catalog_name in self.theme.aspects

    def say(self, node: str, catalog_name: str, value: str, *, view: str = "", target: str | None = None, **more) -> TruthStatement | None:
        spec = CATALOG[catalog_name]
        name = self.label[catalog_name]
        label = f"{name} ({view})" if view else name
        if spec.cardinality == "single":
            if (node, label) in self._single_slots:
                return None  # the base world never says two things on a single-valued slot
            self._single_slots.add((node, label))
        statement = TruthStatement(
            id=-1,
            node=node,
            aspect=label,
            value=value,
            kind=spec.kind,
            activity=VIEW_ACTIVITY.get((catalog_name, view), spec.activity),
            cardinality=spec.cardinality,
            state=spec.state,
            target=target,
            author=self.rng.choice(self.theme.people).split()[0],
            **more,
        )
        self.statements.append(statement)
        return statement

    def slots(self, catalog_name: str) -> list[tuple[str, tuple[str, ...]]]:
        """(view, value pool) for each slot an aspect opens: one, or one per view."""
        spec = CATALOG[catalog_name]
        if catalog_name == "Status":
            views = self.theme.status_views
            return [(self.rng.choice(views) if views and self.rng.random() < 0.5 else "", spec.values)]
        if spec.views:
            return [(view, pool) for view, pool in spec.views.items()]
        return [("", spec.values)]

    def build_statements(self) -> None:
        rng, theme = self.rng, self.theme
        rules = [name for name in theme.aspects if ROOT in CATALOG[name].on and not CATALOG[name].target]
        root_value: dict[tuple[str, str], str] = {}

        # Project-wide rules.
        for name in rules:
            spec = CATALOG[name]
            for view, pool in self.slots(name):
                picks = rng.sample(pool, 2 if spec.cardinality == "multi" else 1)
                for value in picks:
                    self.say(self.root, name, value, view=view)
                root_value[(name, view)] = picks[0]

        # Overrides and additions per unit.
        single_rules = [(n, v, pool) for n in rules if CATALOG[n].cardinality == "single" for v, pool in self.slots(n)]
        multi_rules = [n for n in rules if CATALOG[n].cardinality == "multi"]
        unit_value: dict[tuple[str, str, str], str] = {}
        for unit in self.units:
            for name, view, pool in rng.sample(single_rules, 4):
                value = rng.choice([v for v in pool if v != root_value[(name, view)]])
                unit_value[(unit, name, view)] = value
                self.say(unit, name, value, view=view)
            for name in rng.sample(multi_rules, 3):
                taken = {s.value for s in self.statements if s.aspect == self.label[name]}
                free = [v for v in CATALOG[name].values if v not in taken]
                if free:
                    self.say(unit, name, rng.choice(free))
        for unit in self.subunits:
            parent = self.nodes[unit].parent or self.root
            name, view, pool = rng.choice(single_rules)
            above = unit_value.get((parent, name, view), root_value[(name, view)])
            self.say(unit, name, rng.choice([v for v in pool if v != above]), view=view)

        # Facts about units.
        all_units = self.units + self.subunits
        purposes = rng.sample(CATALOG["Purpose"].values, len(all_units))
        for unit, purpose in zip(all_units, purposes, strict=True):
            self.say(unit, "Purpose", purpose)
            self.say(unit, "Owner", self.nodes[rng.choice(self.people)].name, target=None)
        for name in ("Language", "Framework", "Database", "Runtime", "Location", "Known Issue"):
            if not self.has(name) or UNIT not in CATALOG[name].on:
                continue
            for unit in rng.sample(self.units, 5):
                value = rng.choice(CATALOG[name].values)
                if name == "Location":
                    value += slug(self.nodes[unit].name)
                self.say(unit, name, value)
        for unit in rng.sample(all_units, 8):
            self.say(unit, "Uses", self.nodes[rng.choice(self.tools)].name)
        for unit in rng.sample(self.units, 4):
            other = rng.choice([u for u in self.units if u != unit])
            self.say(unit, "Depends On", self.nodes[other].name, target=other)

        # Work items.
        for item in self.work1 + self.work2 + self.work3:
            role = self.nodes[item].role
            for view, pool in self.slots("Status"):
                self.say(item, "Status", rng.choice(pool), view=view)
            if role != WORK3 or rng.random() < 0.6:
                self.say(item, "Owner", self.nodes[rng.choice(self.people)].name)
            for name in ("Priority", "Deadline", "Effort"):
                if self.has(name) and role in CATALOG[name].on and rng.random() < 0.6:
                    self.say(item, name, rng.choice(CATALOG[name].values))
        planned = [w for w in self.work2 if not self.nodes[w].orphan]
        for item in rng.sample(planned, 2):
            other = rng.choice([w for w in planned if w != item])
            self.say(item, "Depends On", self.nodes[other].identifier, target=other)

        # Records, people, terms, tools.
        decisions = rng.sample(CATALOG["Decision"].values, len(self.records))
        reasons = rng.sample(CATALOG["Rationale"].values, len(self.records))
        for record, decision, reason in zip(self.records, decisions, reasons, strict=True):
            self.say(record, "Decision", decision)
            self.say(record, "Rationale", reason)
            unit = rng.choice(self.units)
            self.say(record, "Affects", self.nodes[unit].name, target=unit)
            self.say(record, "Status", rng.choice(("open", "done")))
        roles = rng.sample(CATALOG["Role"].values, len(self.people))
        for person, role in zip(self.people, roles, strict=True):
            self.say(person, "Role", role)
        for (_, definition), term in zip(theme.terms, self.terms, strict=True):
            self.say(term, "Definition", definition)
        for tool in self.tools:
            self.say(tool, "Purpose", rng.choice(CATALOG["Purpose"].values))

    def order_base(self) -> None:
        """Shuffle, but never mention a node before its parent or a referenced node before it exists."""
        rng = self.rng
        pending = self.statements[:]
        rng.shuffle(pending)
        introduced = {self.root}
        ordered: list[TruthStatement] = []
        people_or_tools = set(self.people) | set(self.tools)
        while pending:
            progressed = False
            for statement in pending[:]:
                node = self.nodes[statement.node]
                parent_ready = node.orphan or node.parent is None or node.parent in introduced
                target_ready = statement.target is None or statement.target in introduced
                if not (parent_ready and target_ready):
                    continue
                if statement.node not in introduced:
                    statement.introduce = statement.node not in people_or_tools
                    introduced.add(statement.node)
                ordered.append(statement)
                pending.remove(statement)
                progressed = True
            if not progressed:
                raise RuntimeError("the world has a dependency cycle")
        self.statements = ordered

    def plant(self) -> None:
        """Add duplicates, explicit changes and contradictions after the base statements."""
        rng = self.rng
        base = list(self.statements)
        by_slot: dict[tuple[str, str], list[TruthStatement]] = {}
        for statement in base:
            by_slot.setdefault(statement.slot, []).append(statement)
        single = [s for s in base if s.cardinality == "single" and len(by_slot[s.slot]) == 1 and self._other_values(s)]
        rng.shuffle(single)
        changing = [s for s in single if s.state][: N_SUPERSESSIONS // 2]
        changing += [s for s in single if not s.state and s.kind in RULE_KINDS][: N_SUPERSESSIONS - len(changing)]
        rivals = [s for s in single if not s.state and s not in changing][:N_CONTRADICTIONS]
        untouched = [s for s in base if s not in changing and s not in rivals]
        repeats = rng.sample(untouched, N_DUPLICATES)
        planted: list[TruthStatement] = []
        for old in repeats:
            planted.append(self._again(old, "duplicate", old.value))
        for old in changing:
            planted.append(self._again(old, "supersede", rng.choice(self._other_values(old)), revision=True))
        for old in rivals:
            planted.append(self._again(old, "contradict", rng.choice(self._other_values(old))))
        rng.shuffle(planted)
        self.statements = base + planted

    def _other_values(self, statement: TruthStatement) -> list[str]:
        name = statement.aspect.split(" (")[0]
        catalog_name = next(c for c, n in self.label.items() if n == name)
        spec = CATALOG[catalog_name]
        if spec.target:
            return [self.nodes[p].name for p in self.people if self.nodes[p].name != statement.value]
        view = statement.aspect.split("(")[1].rstrip(")") if "(" in statement.aspect else ""
        pool = spec.views.get(view, spec.values) if spec.views else spec.values
        return [v for v in pool if v != statement.value]

    def _again(self, old: TruthStatement, role: str, value: str, revision: bool = False) -> TruthStatement:
        return TruthStatement(
            id=-1,
            node=old.node,
            aspect=old.aspect,
            value=value,
            kind=old.kind,
            activity=old.activity,
            cardinality=old.cardinality,
            state=old.state,
            role=role,
            ref=id(old),  # resolved to the statement id in ``number``
            revision=revision,
            author=self.rng.choice(self.theme.people).split()[0],
        )

    def number(self) -> None:
        identity = {id(statement): index for index, statement in enumerate(self.statements)}
        for index, statement in enumerate(self.statements):
            statement.id = index
            if statement.ref is not None:
                statement.ref = identity[statement.ref]

    def mark_implicit(self) -> None:
        """Some rules are said inside a session focused on their unit, without naming it."""
        units = set(self.units + self.subunits)
        candidates = [
            s for s in self.statements if s.role == "base" and s.node in units and s.kind in RULE_KINDS and not s.introduce
        ]
        for statement in self.rng.sample(candidates, min(N_IMPLICIT, len(candidates))):
            statement.focus, statement.implicit = statement.node, True

    # truth after everything was said

    def final(self) -> dict[int, list[int]]:
        """Statements that hold in the end, each with its rival if it is contradicted: id -> group."""
        superseded = {s.ref for s in self.statements if s.role == "supersede"}
        duplicates = {s.id for s in self.statements if s.role == "duplicate"}
        rival_of = {s.ref: s.id for s in self.statements if s.role == "contradict"}
        groups: dict[int, list[int]] = {}
        for statement in self.statements:
            if statement.id in superseded or statement.id in duplicates or statement.role == "contradict":
                continue
            groups[statement.id] = [statement.id] + ([rival_of[statement.id]] if statement.id in rival_of else [])
        return groups

    def questions(self) -> list[Question]:
        final = self.final()
        candidates = [self.statements[i] for i, group in final.items() if len(group) == 1]
        candidates = [s for s in candidates if s.cardinality == "single" or s.aspect == self.label.get("Definition")]
        self.rng.shuffle(candidates)
        chosen: list[TruthStatement] = []
        per_node: dict[str, int] = {}
        for statement in candidates:
            if per_node.get(statement.node, 0) >= 3:
                continue
            per_node[statement.node] = per_node.get(statement.node, 0) + 1
            chosen.append(statement)
            if len(chosen) == N_QUESTIONS:
                break
        return [Question(index, statement.id) for index, statement in enumerate(chosen)]

    def work_orders(self) -> list[WorkOrder]:
        final = self.final()
        orders: list[WorkOrder] = []
        combos = [(unit, activity) for unit in self.units + self.subunits for activity in ("code", "code", "test", "versioning", "operations")]
        self.rng.shuffle(combos)
        for unit, activity in combos:
            expected = self._rules_for(unit, activity, final)
            if not expected:
                continue
            orders.append(WorkOrder(len(orders), unit, activity, with_focus=len(orders) % 2 == 0, expected=expected))
            if len(orders) == N_WORK_ORDERS:
                break
        return orders

    def _rules_for(self, unit: str, activity: str, final: dict[int, list[int]]) -> list[list[int]]:
        """Rules of an activity that apply at a unit: everything on its chain, where a
        single-valued aspect set further down overrides the same aspect further up."""
        chain = [unit]
        while parent := self.nodes[chain[-1]].parent:
            chain.append(parent)
        decided: set[str] = set()
        groups: list[list[int]] = []
        for node in chain:  # nearest first
            here = [self.statements[i] for i in final if self.statements[i].node == node]
            here = [s for s in here if s.kind in RULE_KINDS and s.activity == activity]
            for statement in here:
                if statement.cardinality == "single" and statement.aspect.lower() in decided:
                    continue
                groups.append(final[statement.id])
            decided.update(s.aspect.lower() for s in here if s.cardinality == "single")
        return groups


def generate(name: str, theme_key: str, seed: int) -> World:
    """Build a world. Same arguments, same world - byte for byte."""
    theme = THEMES[theme_key]
    builder = _Builder(theme, seed)
    builder.build_nodes()
    builder.build_statements()
    builder.order_base()
    builder.plant()
    builder.number()
    builder.mark_implicit()
    return World(
        name=name,
        theme=theme_key,
        seed=seed,
        scaffold_yaml=scaffold_yaml(theme),
        ontology_yaml=ontology_yaml(theme),
        guide=guide(theme),
        nodes=builder.nodes,
        statements=builder.statements,
        questions=builder.questions(),
        work_orders=builder.work_orders(),
    )


def aspect_spec(world: World, label: str) -> AspectSpec:
    name = label.split(" (")[0]
    theme = THEMES[world.theme]
    return CATALOG[next(c for c, n in theme.aspects.items() if n == name)]


WORLDS = {
    # name: (theme, seed). Development and acceptance never share a theme.
    "dev": ("lumen", 20261201),
    "acceptance": ("harbor", 20261202),
}
