"""Documents: stored whole, versioned, and cut into sections for retrieval.

Markdown is split at headings into sections of at most ``SECTION_MAX_CHARS``
characters. The first H1 is the title; deeper headings form the heading path
of a section ("Deployment › Rollback"). Code fences are respected, so a ``#``
comment inside code never starts a section.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .constants import ROOT_ID, SECTION_MAX_CHARS
from .embedding import EmbeddingUnavailable, section_text
from .errors import Invalid, NotFound
from .graph import Graph
from .model import Document, Section

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_KEY = re.compile(r"^[\w][\w./:#@+-]{0,199}$")


def split_markdown(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Return ``(title, [(heading path, section text), ...])``."""
    title = ""
    path: list[tuple[int, str]] = []
    sections: list[tuple[str, str]] = []
    buffer: list[str] = []
    in_fence: str | None = None

    def flush() -> None:
        body = "\n".join(buffer).strip()
        buffer.clear()
        if body:
            heading = " › ".join(name for _, name in path)
            sections.extend((heading, piece) for piece in _pieces(body))

    for line in text.splitlines():
        fence = _FENCE.match(line)
        if fence:
            if in_fence is None:
                in_fence = fence.group(1)
            elif in_fence == fence.group(1):
                in_fence = None
            buffer.append(line)
            continue
        heading = None if in_fence else _HEADING.match(line)
        if heading is None:
            buffer.append(line)
            continue
        flush()
        level, name = len(heading.group(1)), heading.group(2).strip()
        if level == 1 and not title:
            title = name
            path.clear()
            continue
        while path and path[-1][0] >= level:
            path.pop()
        path.append((level, name))
    flush()
    return title, sections


def _pieces(body: str, limit: int = SECTION_MAX_CHARS) -> list[str]:
    """Cut an over-long section at blank lines, then at line breaks, then hard."""
    if len(body) <= limit:
        return [body]
    pieces: list[str] = []
    current = ""
    for paragraph in re.split(r"\n\s*\n", body):
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= limit:
            current = candidate
            continue
        if current:
            pieces.append(current)
        current = paragraph
        while len(current) > limit:
            cut = current.rfind("\n", limit // 3, limit)
            if cut == -1:
                cut = current.rfind(" ", limit // 3, limit)
            if cut == -1:
                cut = limit
            pieces.append(current[:cut].rstrip())
            current = current[cut:].lstrip()
    if current:
        pieces.append(current)
    return pieces


@dataclass(frozen=True, slots=True)
class Written:
    document: Document
    sections: int
    new_version: bool


def write_document(graph: Graph, key: str, text: str, *, node: str = "", title: str = "", author: str = "") -> Written:
    """Store or version a document. ``node`` may be a node id, name or alias."""
    key = key.strip()
    if not _KEY.match(key):
        raise Invalid("a document key is a short path-like name such as 'docs/deploy.md' (no spaces)")
    if not text.strip():
        raise Invalid("the document is empty")
    node_id: str | None = None
    if node.strip():
        found = graph.placer.recognize(node.strip(), focus=graph.default_focus())
        if found is None:
            raise NotFound(f"unknown node '{node}'")
        node_id = None if found.id == ROOT_ID else found.id
    found_title, sections = split_markdown(text)
    title = title.strip() or found_title or key.rsplit("/", 1)[-1]
    if not sections:
        sections = [("", text.strip()[:SECTION_MAX_CHARS])]
    vectors = None
    if graph.embedder is not None:
        try:
            vectors = graph.embedder.embed([section_text(title, heading, body) for heading, body in sections])
        except EmbeddingUnavailable:
            vectors = None
    before = graph.store.get_document(key)
    stored = graph.store.put_document(Document(key, title, text, node=node_id, author=author), sections, vectors)
    graph.store.log("document_written", {"key": key, "version": stored.version, "sections": len(sections), "author": author})
    return Written(stored, len(sections), before is None or before.version != stored.version)


def find_document(graph: Graph, key: str) -> Document | None:
    """Exact key first; otherwise the one document whose key contains the text."""
    exact = graph.store.get_document(key.strip())
    if exact is not None:
        return exact
    wanted = key.strip().lower()
    partial = [d for d in graph.store.list_documents() if wanted and wanted in d.key.lower()]
    return graph.store.get_document(partial[0].key) if len(partial) == 1 else None


def read_document(graph: Graph, key: str, section: str = "") -> str:
    """Full text of a document, or only the sections whose heading contains ``section``."""
    document = find_document(graph, key)
    if document is None:
        similar = [d.key for d in graph.store.list_documents() if key.strip().lower() in d.key.lower()][:10]
        hint = f" Did you mean: {', '.join(similar)}?" if similar else ""
        raise NotFound(f"no document '{key}'.{hint}")
    where = f" · node {graph.path(document.node)}" if document.node else ""
    head = f"{document.key} · {document.title} · version {document.version}{where}"
    if not section.strip():
        return f"{head}\n\n{document.text}"
    sections: list[Section] = graph.store.sections_of(document.key)
    wanted = section.strip().lower()
    chosen = [s for s in sections if wanted in s.heading.lower()]
    if not chosen:
        headings = sorted({s.heading for s in sections if s.heading})
        raise NotFound(f"no section matching '{section}' in {document.key}. Sections: {'; '.join(headings) or '(none)'}")
    parts = [f"## {s.heading}\n{s.text}" if s.heading else s.text for s in chosen]
    return f"{head}\n\n" + "\n\n".join(parts)
