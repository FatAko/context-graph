"""The MCP server: tools for the agent, as a thin proxy to the local service.

Standard library only and Python 3.9 compatible, so that it starts in
milliseconds under any ``python3`` - no virtual environment, no start-up
timeout. It speaks JSON-RPC 2.0 over stdio (one JSON message per line) and
implements exactly what a tools-only server needs: ``initialize``, ``ping``,
``tools/list`` and ``tools/call``.
"""

from __future__ import annotations

import json
import os
import sys

from . import __version__, client
from .constants import (
    ACTIVITY_NAMES,
    KINDS,
    MODALITIES,
    NEIGHBORHOOD_MAX_DEPTH,
    NEIGHBORHOOD_MAX_FANOUT,
    SEARCH_MAX_STATEMENTS,
)

SUPPORTED_PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

INSTRUCTIONS = (
    "ContextGraph is this project's structured memory of rules, decisions and facts. Matching entries are added to "
    "prompts automatically; use cg_search for anything else you need to know before assuming or asking. Store durable "
    "statements the user makes with cg_remember. Never resolve conflicts or forget statements without an explicit "
    "decision by the user."
)


def _tool(name, description, properties=None, required=(), read_only=False):
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties or {},
            "required": list(required),
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": read_only, "openWorldHint": False},
    }


_TEXT = {"type": "string"}

TOOLS = [
    _tool(
        "cg_search",
        "Search the context graph for stored rules, decisions, facts and document sections - ranked exactly like the "
        "automatic injection, but without leaving out what this session has already seen. Use it when you need "
        "project knowledge that was not injected: before assuming a convention, and before asking the user "
        "something the team may already have decided.",
        {
            "query": {"type": "string", "description": "What you want to know, in natural language. Name nodes by id or name if you can."},
            "limit": {"type": "integer", "description": "Maximum number of statements (default 10).", "minimum": 1, "maximum": SEARCH_MAX_STATEMENTS},
        },
        ["query"],
        read_only=True,
    ),
    _tool(
        "cg_neighborhood",
        "Show what surrounds a node: its parent and children, nodes linked by typed edges (owner, dependencies ...) "
        "up to the given depth, and the node's own statements. Nodes with more than %d links are listed but not expanded."
        % NEIGHBORHOOD_MAX_FANOUT,
        {
            "node": {"type": "string", "description": "Node id, name or alias."},
            "depth": {
                "type": "integer",
                "description": "How many hops to follow, 1 to %d (default 1)." % NEIGHBORHOOD_MAX_DEPTH,
                "minimum": 1,
                "maximum": NEIGHBORHOOD_MAX_DEPTH,
            },
        },
        ["node"],
        read_only=True,
    ),
    _tool(
        "cg_remember",
        "Store a durable rule, decision or fact in the context graph, as an agent statement: a convention, a "
        "decision, a status, an owner, the meaning of a term. Use it for what would otherwise be lost - something that "
        "came out of the work and the user confirmed, or what the user asks you to record. What the user types is "
        "usually captured automatically (the session start message says whether); do not store that a second time. "
        "Do NOT store one-off instructions, your own guesses, or secrets. Give node, aspect and "
        "value explicitly whenever you can (cg_ontology lists the vocabulary) - then nothing has to be inferred. "
        "Set revision=true only if the user explicitly replaces what held before; mark undecided ideas with "
        "modality='proposed'. The answer says where the statement landed and whether it conflicts with existing ones.",
        {
            "statement": {"type": "string", "description": "One complete, self-contained sentence stating the fact including its subject."},
            "node": {"type": "string", "description": "What it is about: node id or name. Omit to use the session's focus; 'global' if it applies everywhere."},
            "type": {"type": "string", "description": "Node type, only needed if the node does not exist yet."},
            "parent": {"type": "string", "description": "Parent node of a new node, if the user named it."},
            "aspect": {"type": "string", "description": "The property being set, e.g. 'Indentation' or 'Status (Jira)'. Use names from cg_ontology."},
            "value": {"type": "string", "description": "The value, short and canonical, e.g. '4 spaces'."},
            "kind": {"type": "string", "enum": list(KINDS)},
            "modality": {"type": "string", "enum": list(MODALITIES)},
            "activity": {"type": "string", "enum": list(ACTIVITY_NAMES)},
            "revision": {"type": "boolean", "description": "True only if this explicitly changes an earlier statement."},
        },
        ["statement"],
    ),
    _tool("cg_conflicts", "List open conflicts: statements that contradict each other and wait for a human decision.", read_only=True),
    _tool(
        "cg_resolve",
        "Resolve a conflict in favour of one statement; the others stop being active. ONLY after the user has "
        "explicitly decided which statement holds - never on your own judgement.",
        {
            "conflict": {"type": "integer", "description": "Conflict number (C7 -> 7)."},
            "winner": {"type": "integer", "description": "Id of the statement that holds (#12 -> 12)."},
        },
        ["conflict", "winner"],
    ),
    _tool(
        "cg_forget",
        "Mark a statement as rejected. It stays in the history but is no longer used. ONLY when the user explicitly "
        "asks to drop it.",
        {"statement": {"type": "integer", "description": "Statement id (#12 -> 12)."}},
        ["statement"],
    ),
    _tool(
        "cg_ontology",
        "Show the node types, the aspects (allowed property names with their views), the edges and the team's "
        "modelling guide. Read it before your first cg_remember in a session.",
        read_only=True,
    ),
    _tool(
        "cg_read_document",
        "Read a stored document in full, or only the sections whose heading contains the given text.",
        {"key": _TEXT, "section": {"type": "string", "description": "Part of a section heading (optional)."}},
        ["key"],
        read_only=True,
    ),
    _tool(
        "cg_write_document",
        "Store or update a markdown document. It is kept whole, versioned (older versions stay), and searchable by "
        "section. Optionally assign it to a node so it counts as linked to that node.",
        {
            "key": {"type": "string", "description": "Stable path-like key without spaces, e.g. 'docs/deploy.md'."},
            "text": {"type": "string", "description": "The full markdown text."},
            "node": {"type": "string", "description": "Node id or name the document belongs to (optional)."},
        },
        ["key", "text"],
    ),
    _tool("cg_status", "Show graph, focus, provider, queue and counters for this session.", read_only=True),
]
_TOOL_NAMES = {tool["name"] for tool in TOOLS}


def call_tool(name, arguments):
    """Forward a tool call to the service. Returns ``(text, is_error)``."""
    if name not in _TOOL_NAMES:
        return "Unknown tool: %s" % name, True
    payload = {
        "session": os.environ.get("CLAUDE_CODE_SESSION_ID", ""),
        "cwd": os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd(),
        "arguments": arguments or {},
    }
    path = "/tool/" + name[len("cg_") :]
    try:
        try:
            answer = client.post(path, payload, timeout=150.0)
        except client.ServiceError as error:
            if error.status:
                raise
            # Not running: start it and try once more.
            if client.ensure_service(wait=20.0) is None:
                return "The ContextGraph service is not running and could not be started. Try /context-graph status.", True
            answer = client.post(path, payload, timeout=150.0)
    except client.ServiceError as error:
        return str(error), True
    return str(answer.get("text", "")), False


def handle(message):
    """Answer one JSON-RPC message. Returns the response object, or None for notifications."""
    if not isinstance(message, dict):
        return _error(None, -32600, "Invalid Request")
    method, request_id = message.get("method"), message.get("id")
    if request_id is None:
        return None  # a notification (notifications/initialized, cancelled ...): nothing to answer
    params = message.get("params") or {}
    if method == "initialize":
        wanted = params.get("protocolVersion")
        version = wanted if wanted in SUPPORTED_PROTOCOLS else SUPPORTED_PROTOCOLS[0]
        return _result(
            request_id,
            {
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "contextgraph", "title": "ContextGraph", "version": __version__},
                "instructions": INSTRUCTIONS,
            },
        )
    if method == "ping":
        return _result(request_id, {})
    if method == "tools/list":
        return _result(request_id, {"tools": TOOLS})
    if method == "tools/call":
        text, is_error = call_tool(params.get("name"), params.get("arguments"))
        return _result(request_id, {"content": [{"type": "text", "text": text}], "isError": is_error})
    return _error(request_id, -32601, "Method not found: %s" % method)


def _result(request_id, result):
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _error(request_id, code, message):
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def serve(stdin=None, stdout=None):
    """Read messages line by line until stdin closes."""
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            response = _error(None, -32700, "Parse error")
        else:
            if isinstance(message, list):  # a batch
                answers = [answer for answer in (handle(m) for m in message) if answer is not None]
                response = answers or None
            else:
                response = handle(message)
        if response is not None:
            stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            stdout.flush()
