"""Turning a reading into the text a session receives.

Blocks, in this order and only if they have content:

``GLOSSARY``       definitions of the terms the prompt uses
``CONTEXT GRAPH``  statements grouped by node path, with kind, aspect, id, origin,
                   the markers ``proposed``/``open``/``extracted`` and a warning on open conflicts
``DOCUMENTS``      up to three sections with a short excerpt
``NOTE``           identifiers the prompt names that the graph does not know

The text stays below the size at which Claude Code replaces hook output with a
file reference; the lowest-ranked items are dropped first.
"""

from __future__ import annotations

import time

from .constants import DEFAULT_MODALITY, INJECTION_HARD_LIMIT_CHARS, SOURCE_AGENT, SOURCE_EXTRACTION
from .graph import Graph
from .model import Node, Section, Statement
from .reader import Reading
from .text import match_key, shorten

HOOK_EXCERPT_CHARS = 160
SEARCH_EXCERPT_CHARS = 400


def origin(statement: Statement) -> str:
    """Who said it, how it got here, and when."""
    parts = [f"#{statement.id}"]
    if statement.source == SOURCE_AGENT:
        parts.append("agent")
    elif statement.author:
        parts.append(statement.author)
    if statement.source == SOURCE_EXTRACTION:
        parts.append("extracted")
    if statement.created_at:
        parts.append(time.strftime("%Y-%m-%d", time.localtime(statement.created_at)))
    text = f"({' · '.join(parts)})"
    return f"{text} ← {statement.document}" if statement.document else text


def statement_line(statement: Statement, conflict: int | None = None) -> str:
    marks = f"{statement.kind} · {statement.label}"
    if statement.modality != DEFAULT_MODALITY:
        marks += f", {statement.modality}"
    line = f"- [{marks}] {statement.text} {origin(statement)}"
    if conflict is not None:
        line += f" ⚠ open conflict C{conflict}: ask the user before relying on this"
    return line


def glossary_line(term: Node, statements: list[Statement]) -> str:
    aliases = f" (also: {', '.join(term.aliases[:4])})" if term.aliases else ""
    meanings = []
    for statement in statements:
        body = statement.value if match_key(statement.aspect) == "definition" else statement.text
        meanings.append(f"{body} (#{statement.id})")
    return f"- {term.name}{aliases}: {'; '.join(meanings)}"


def section_line(section: Section, excerpt_chars: int) -> str:
    head = " › ".join(part for part in (section.title, section.heading) if part)
    return f"- {section.document} · {head}: {shorten(section.text, excerpt_chars)}"


def unknown_note(unknown: tuple[str, ...]) -> str:
    listed = ", ".join(unknown)
    verb = "was" if len(unknown) == 1 else "were"
    return (
        f"NOTE (not in graph): {listed} {verb} not found in the graph - do not guess what "
        f"{'it refers' if len(unknown) == 1 else 'they refer'} to; check the primary source or ask the user."
    )


def format_reading(
    graph: Graph,
    reading: Reading,
    *,
    excerpt_chars: int = HOOK_EXCERPT_CHARS,
    budget: int = INJECTION_HARD_LIMIT_CHARS,
) -> str:
    """Render a reading. Returns '' if there is nothing to say."""
    if reading.empty:
        return ""
    statements, sections = len(reading.statements), len(reading.sections)
    while True:
        text = _render(graph, reading, statements, sections, excerpt_chars)
        if len(text) <= budget or (statements == 0 and sections == 0):
            return text
        if sections:
            sections -= 1
        else:
            statements -= 1


def _render(graph: Graph, reading: Reading, statements: int, sections: int, excerpt_chars: int) -> str:
    blocks: list[str] = []
    if reading.glossary:
        lines = [glossary_line(term, found) for term, found in reading.glossary]
        blocks.append("GLOSSARY (authoritative for terminology):\n" + "\n".join(lines))

    shown = reading.statements[:statements]
    body: list[str] = []
    groups: dict[str, list[str]] = {}
    for scored in shown:
        statement = scored.statement
        groups.setdefault(statement.node, []).append(statement_line(statement, reading.conflicts.get(statement.id)))
    # The most specific node first: that is the order in which rules override each other.
    depth = {node_id: len(graph.store.ancestors(node_id)) for node_id in groups}
    for node_id in sorted(groups, key=lambda n: -depth[n]):
        body.append(f"## {graph.path(node_id)}")
        body += groups[node_id]
    if reading.updates:
        shown_ids = {scored.statement.id for scored in shown}
        body.append("CHANGED since it was shown earlier in this session:")
        body += [_update_line(old, new, shown_ids) for old, new in reading.updates]
    if body:
        focus = f" · focus: {graph.path(reading.focus.focus)}" if reading.explicit_focus else ""
        head = (
            f'CONTEXT GRAPH "{graph.name}"{focus}: what this project has on record for this prompt. '
            "Rules and decisions are binding; a more specific scope overrides a broader one."
        )
        blocks.append(head + "\n" + "\n".join(body))

    if sections:
        lines = [section_line(section, excerpt_chars) for section, _ in reading.sections[:sections]]
        blocks.append("DOCUMENTS (full text with cg_read_document):\n" + "\n".join(lines))
    if reading.unknown:
        blocks.append(unknown_note(reading.unknown))
    return "\n\n".join(blocks)


def _update_line(old: Statement, new: Statement | None, shown: set[int]) -> str:
    if new is None:
        return f"- #{old.id} was withdrawn and no longer holds: {shorten(old.text, 100)}"
    if new.id in shown:
        return f"- #{old.id} no longer holds; #{new.id} above replaces it."
    return f"- #{old.id} no longer holds; now: [{new.kind} · {new.label}] {new.text} {origin(new)}"


def format_conflicts(graph: Graph) -> str:
    """Open conflicts with the statements involved, for humans and for ``cg_conflicts``."""
    conflicts = graph.store.list_conflicts()
    if not conflicts:
        return "No open conflicts."
    lines = [f"{len(conflicts)} open conflict(s). Each needs a human decision: which statement holds?"]
    for conflict in conflicts:
        reason = f" - {conflict.note}" if conflict.note else ""
        lines.append(f"C{conflict.id} ({conflict.kind}){reason}")
        for statement in graph.store.get_statements(conflict.statements):
            state = "" if statement.active else f" [{statement.status}]"
            lines.append(f"  {graph.path(statement.node)}: {statement_line(statement)[2:]}{state}")
    lines.append("Resolve with cg_resolve(conflict, winner) once the user has decided.")
    return "\n".join(lines)
