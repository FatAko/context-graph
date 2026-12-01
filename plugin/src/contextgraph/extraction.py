"""Extraction: a model proposes statements, nothing more.

The prompt carries what the model needs to propose well - the node types with
their prose, the aspect vocabulary with views, the team's guide, the current
focus and the nodes that already exist around it. What the model returns is
parsed into :class:`Proposal` objects; from there on the deterministic write
path decides.

Two things are put right before that: one utterance sets one value per
single-valued slot, and a claimed change has to hold up when the wording is
judged on its own, without the graph in view.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .config import Ontology
from .config.ontology import split_view
from .constants import ACTIVITIES, CAPTURE_MAX_CHARS, KINDS
from .focus import FocusScope
from .graph import Graph
from .llm import Llm, LlmError, Route
from .model import Node
from .recognition import Recognizer
from .text import norm, shorten
from .writer import Proposal, ProposalError

MAX_KNOWN_NODES = 40
MAX_CURRENT_VALUES = 30
MAX_VALUES_PER_NODE = 8
MAX_CHILDREN = 12

_INTRO = """\
You maintain a Context Graph: a structured project memory of rules, decisions and facts.
From one UTTERANCE you extract the statements that should stay valid beyond this moment.

A statement is
- a rule, convention or preference for how to work ("write tests with pytest", "never use lodash"). An instruction
  that establishes a convention IS a rule, even when it is phrased as a request;
- a decision that was made;
- a fact about the state of something: status, owner, deadline, technology in use, the meaning of a term.
  State is a statement too: it stays valid until someone changes it.

Not a statement: one-off work requests ("fix the bug in foo.py", "add a test for this"), questions, greetings,
thanks, small talk, reasoning, guesses, and anything about the conversation itself. Most utterances contain no
statement or exactly one. When in doubt, extract nothing.

Each statement is a JSON object with these fields:
- "node": what the statement is about. If it is one of the KNOWN NODES, use its id verbatim. Otherwise give the name
  of the thing; if it has an identifier, put the identifier first ("S2.1A Order import"). The kind of thing is not
  part of its name: "the Checkout epic" is called "Checkout". If the utterance says where a new thing belongs, give a
  path from coarse to fine (["I2", "S2.1A Order import"]).
  Use "" if the utterance names nothing: "here", "this one", "in this component" or a bare "we" all mean the
  CURRENT FOCUS, and "" is how you say that. Never substitute a broader node (such as the whole project) for a
  thing that was not named. Use "global" only if the utterance explicitly says it applies everywhere.
  The topic of a rule (tests, naming, commits) belongs in the aspect, never in the node.
- "type": only if the node is not a KNOWN NODE: one of the NODE TYPES.
- "aspect": the property being set. Choose from ASPECTS and copy the name verbatim; take the closest one even if
  the utterance words it differently. Add a view in parentheses ("Status (Jira)") only if the utterance itself names
  that view ("on the board", "in Jira") - otherwise use the plain name. Invent a new, short aspect name only if
  truly none of the ASPECTS fits.
- "value": the value, short and canonical ("4 spaces", "PostgreSQL 16", "Anna Schmidt", "done"). For aspects marked
  "-> node", put the exact name or id of the other node. Several values of a multi-valued aspect are separate
  statements; a single-valued aspect gets exactly one statement per node - keep a rule and its details together
  instead of splitting them. If CURRENT VALUES shows the same value in another spelling, reuse that spelling.
- "kind": {kinds}.
- "modality": {modalities}. A proposal is NEVER a decision.
- "activity": when the statement matters, one of:
{activities}
- "polarity": "+" normally; "-" only if the utterance negates or lifts exactly this value ("lodash is allowed again").
- "revision": true if the utterance explicitly changes what held before ("from now on", "we switch to", "no longer",
  "instead", "ab jetzt", "statt"). An update of current state (status, owner, deadline, priority) is always a
  revision. Otherwise false: seeing a different earlier value does NOT make it a revision.
- "text": one complete, self-contained sentence stating the fact and its subject, in the language of the utterance.
  No pronouns that need the conversation to be understood. It says what the utterance says and nothing more:
  never mention an earlier value that the utterance itself does not mention.
"""

_REVISION_CHECK = """\
You check one thing about a message: does its WORDING say that something changes?

You get a MESSAGE and the STATEMENTS that were extracted from it. For each statement answer true if the message
itself says that it replaces, switches, moves, renames, lifts or ends what held before ("from now on", "we are
switching to", "no longer", "instead of", "has moved to", "ab jetzt", "statt", "nicht mehr"), or if the statement
updates current state: a status, an owner, a deadline, a priority. Answer false if the message simply says how
things are - even if you suspect that something else used to hold.

Respond ONLY with a JSON list of true/false values, one per statement, in the same order."""

_OUTRO = "Respond ONLY with a JSON list of such objects. Respond with [] if the utterance contains no durable statement."


def system_prompt(ontology: Ontology, guide: str = "") -> str:
    """The stable part of the extraction prompt: instructions, vocabulary and the team's guide."""
    intro = _INTRO.format(
        kinds=", ".join(f'"{kind}"' for kind in KINDS),
        modalities='"valid" (decided, observed or confirmed), "proposed" (suggested, not decided), "open" (explicitly unresolved)',
        activities="\n".join(f"    {name}: {details[0]}" for name, details in ACTIVITIES.items()),
    )
    parts = [intro, "NODE TYPES\n" + _types(ontology), "ASPECTS\n" + _aspects(ontology)]
    protected = [a.name for a in ontology.aspects.values() if a.protected]
    if protected:
        parts.append("Never emit statements for these aspects, humans maintain them: " + ", ".join(protected) + ".")
    if guide.strip():
        parts.append("GUIDE (how this team models things)\n" + guide.strip())
    parts.append(_OUTRO)
    return "\n\n".join(parts)


def _types(ontology: Ontology) -> str:
    lines = []
    for definition in ontology.creatable_types:
        line = f"- {definition.id}: {definition.description}"
        if definition.parents:
            line += f" Lives below: {', '.join(definition.parents)}."
        if definition.id_pattern:
            line += f" Identifier pattern: {definition.id_pattern}"
        lines.append(line)
        if definition.use_when:
            lines.append(f"    Use when: {definition.use_when}")
        if definition.not_when:
            lines.append(f"    Not when: {definition.not_when}")
        for example in definition.examples[:3]:
            lines.append(f'    Example: "{example}"')
    return "\n".join(lines) or "- (no type can be created)"


def _aspects(ontology: Ontology) -> str:
    lines = []
    for aspect in ontology.aspects.values():
        if aspect.protected:
            continue
        name = aspect.name
        if aspect.views:
            name += f" (views: {', '.join(aspect.views)}; written like \"{aspect.name} ({aspect.views[0]})\")"
        value = f"-> node ({', '.join(aspect.target)})" if aspect.value_type == "reference" else aspect.value_type
        scope = f"; for {', '.join(aspect.applies_to)}" if aspect.applies_to else ""
        lines.append(f"- {name} - {aspect.cardinality}, {value}{scope}: {aspect.description}")
    return "\n".join(lines) or "- (none defined; propose short aspect names)"


@dataclass(frozen=True, slots=True)
class Context:
    """What the extraction needs to know about the session it works for."""

    focus: str
    scope: FocusScope
    author: str = "user"


def known_nodes(graph: Graph, text: str, context: Context) -> list[Node]:
    """Nodes worth showing to the model: those the utterance names, the focus chain, the focus's surroundings."""
    recognizer = Recognizer(graph.store, graph.ontology)
    chosen: dict[str, Node] = {}

    def add(node: Node | None) -> None:
        if node is not None and node.parent is not None and len(chosen) < MAX_KNOWN_NODES:
            chosen.setdefault(node.id, node)

    mentioned = recognizer.recognize(text, context.scope).nodes
    for node in mentioned:
        add(node)
    for node_id in context.scope.chain:
        add(graph.store.get_node(node_id))
    for node in mentioned:
        for ancestor in graph.store.ancestors(node.id):
            add(ancestor)
    for node in graph.store.children(context.focus)[:MAX_CHILDREN]:
        add(node)
    for node in mentioned:
        for child in graph.store.children(node.id)[:MAX_CHILDREN]:
            add(child)
    for node_id in sorted(context.scope.linked):
        add(graph.store.get_node(node_id))
    for node in graph.scaffold.nodes.values():
        add(graph.store.get_node(node.id))
    return list(chosen.values())


def user_prompt(graph: Graph, text: str, context: Context) -> str:
    """The changing part of the prompt: focus, known nodes, their current values, the utterance."""
    nodes = known_nodes(graph, text, context)
    focus = graph.store.get_node(context.focus)
    lines = []
    if focus is not None and focus.parent is not None:
        lines.append(f"CURRENT FOCUS: {graph.path(focus.id)} (id: {focus.id}, type: {focus.type})")
        lines.append("Attach each statement to the most specific node it is about; use the focus only if nothing more specific is named.")
    else:
        lines.append("CURRENT FOCUS: none")
    lines.append("")
    lines.append("KNOWN NODES (id | type | path)")
    lines += [f"- {n.id} | {n.type} | {graph.path(n.id)}" + (f" (also: {', '.join(n.aliases[:3])})" if n.aliases else "") for n in nodes]
    if not nodes:
        lines.append("- (none)")
    values = _current_values(graph, nodes, context)
    if values:
        lines.append("")
        lines.append("CURRENT VALUES (node id · aspect: value) - for spelling only; never copy a view from here")
        lines += values
    lines.append("")
    lines.append(f"UTTERANCE (by {context.author or 'user'}):")
    lines.append(text[:CAPTURE_MAX_CHARS])
    return "\n".join(lines)


def _current_values(graph: Graph, nodes: list[Node], context: Context) -> list[str]:
    """Recent values on the nodes at hand, most relevant node first, so the model reuses spellings."""
    lines: list[str] = []
    for node in nodes:
        if node.scaffold and node.id not in context.scope.chain:
            continue
        recent = graph.store.statements_for([node.id])[-MAX_VALUES_PER_NODE:]
        lines += [f"- {s.node} · {s.label}: {shorten(s.value, 60)}" for s in recent]
        if len(lines) >= MAX_CURRENT_VALUES:
            break
    return lines[:MAX_CURRENT_VALUES]


@dataclass(slots=True)
class Extraction:
    proposals: list[Proposal]
    dropped: list[str]  # why a returned item could not become a proposal


def extract(graph: Graph, text: str, context: Context, llm: Llm, route: Route) -> Extraction:
    """Ask the extraction model for the statements in one utterance."""
    answer = llm.ask_json(
        user_prompt(graph, text, context),
        system=system_prompt(graph.ontology, graph.files.guide),
        model=route.extract_model,
        environment=route.environment,
    )
    extraction = parse_answer(answer)
    extraction.proposals = consolidate(extraction.proposals, graph.ontology)
    extraction.proposals = confirm_revisions(extraction.proposals, text, graph.ontology, llm, route)
    return extraction


def confirm_revisions(proposals: list[Proposal], text: str, ontology: Ontology, llm: Llm, route: Route) -> list[Proposal]:
    """Whether an utterance announces a change is a matter of its wording alone.

    The extraction model sees the current values and tends to call every different
    value a change - which would silently replace what should become a conflict for
    a human to decide. So every such claim is put to the model once more, this time
    without the graph in view. Without a clear yes the claim does not stand: the
    worst case is then a conflict, never a lost statement.
    """
    claimed = [index for index, proposal in enumerate(proposals) if proposal.revision and not _is_status(proposal, ontology)]
    if not claimed:
        return proposals
    listing = "\n".join(f"{number}. {proposals[index].aspect}: {proposals[index].value}" for number, index in enumerate(claimed, 1))
    try:
        answer = llm.ask_json(
            f"MESSAGE\n{text}\n\nSTATEMENTS\n{listing}",
            system=_REVISION_CHECK,
            model=route.extract_model,
            environment=route.environment,
        )
    except LlmError:
        answer = None
    verdicts = answer if isinstance(answer, list) and len(answer) == len(claimed) else [False] * len(claimed)
    confirmed = list(proposals)
    for index, verdict in zip(claimed, verdicts, strict=True):
        if verdict is not True:
            confirmed[index] = replace(confirmed[index], revision=False)
    return confirmed


def _is_status(proposal: Proposal, ontology: Ontology) -> bool:
    """A lifecycle status is current state by definition: its newest statement always replaces the older one."""
    definition = ontology.aspect(split_view(proposal.aspect)[0])
    return definition is not None and definition.value_type == "status"


def consolidate(proposals: list[Proposal], ontology: Ontology) -> list[Proposal]:
    """One utterance sets one value per node and single-valued aspect.

    A model sometimes splits one rule into two statements on the same slot ("raise
    AppError" and "define AppError in the file"). Written separately they would
    contradict each other; they are one statement and are joined into one.
    """
    position: dict[tuple, int] = {}
    values: dict[tuple, set[str]] = {}
    result: list[Proposal] = []
    for proposal in proposals:
        name, view = split_view(proposal.aspect)
        definition = ontology.aspect(name)
        if definition is None or definition.cardinality != "single" or definition.value_type == "reference":
            result.append(proposal)
            continue
        key = (tuple(norm(part) for part in proposal.node), norm(name), norm(view), proposal.modality)
        if key not in position:
            position[key] = len(result)
            values[key] = {norm(proposal.value)}
            result.append(proposal)
        elif norm(proposal.value) not in values[key]:
            values[key].add(norm(proposal.value))
            first = result[position[key]]
            result[position[key]] = replace(
                first,
                value=f"{first.value}; {proposal.value}",
                text=f"{first.text.rstrip()} {proposal.text.strip()}",
                revision=first.revision or proposal.revision,
            )
    return result


def parse_answer(answer: object) -> Extraction:
    """Turn whatever the model returned into proposals; unusable items are dropped with a reason."""
    if isinstance(answer, dict):
        answer = answer.get("statements") if isinstance(answer.get("statements"), list) else [answer]
    if not isinstance(answer, list):
        return Extraction([], [f"expected a list, got {type(answer).__name__}"])
    proposals, dropped = [], []
    for item in answer:
        try:
            proposals.append(Proposal.from_raw(item))
        except ProposalError as error:
            dropped.append(str(error))
    return Extraction(proposals, dropped)
