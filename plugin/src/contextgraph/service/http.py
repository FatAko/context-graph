"""The HTTP face of the service. Bound to 127.0.0.1 only.

A browser page must never be able to drive the service, so every request is
refused that carries an ``Origin`` header, is not ``application/json`` or
addresses another host name (DNS rebinding).
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .. import paths
from ..constants import SOURCE_AGENT, SOURCE_HUMAN, SOURCES
from ..documents import read_document
from ..errors import ContextGraphError, Invalid, NotFound
from ..formatting import format_conflicts
from ..llm import LlmError
from ..loader import load_jsonl
from . import commands
from .core import Service

log = logging.getLogger("contextgraph.http")

MAX_BODY_BYTES = 8 * 1024 * 1024
#: ``/drain`` waits this long unless the caller says otherwise.
DRAIN_TIMEOUT_SECONDS = 600.0
_LOCAL_HOSTS = ("127.0.0.1", "localhost")


class Api:
    """Maps request paths to service calls. Every handler takes and returns JSON-able dicts."""

    def __init__(self, service: Service, shutdown: Callable[[], None]):
        self.service = service
        self._shutdown = shutdown
        self.routes: dict[str, Callable[[dict], dict]] = {
            "/status": self.status,
            "/session/start": self.session_start,
            "/prompt": self.prompt,
            "/command": self.command,
            "/tool/search": self.tool_search,
            "/tool/neighborhood": self.tool_neighborhood,
            "/tool/remember": self.tool_remember,
            "/tool/conflicts": self.tool_conflicts,
            "/tool/resolve": self.tool_resolve,
            "/tool/forget": self.tool_forget,
            "/tool/ontology": self.tool_ontology,
            "/tool/read_document": self.tool_read_document,
            "/tool/write_document": self.tool_write_document,
            "/tool/status": self.tool_status,
            "/remember": self.remember,
            "/load": self.load,
            "/drain": self.drain,
            "/shutdown": self.shutdown,
        }

    # --- sessions and hooks ----------------------------------------------------

    def _session(self, payload: dict):
        """The session a request speaks for. The command line names a graph instead of a session."""
        if payload.get("graph"):
            return self.service.cli_session(str(payload["graph"]), str(payload.get("author") or ""))
        session = self.service.session(str(payload.get("session") or ""), str(payload.get("cwd") or ""), payload.get("routing"))
        if payload.get("author") and not session.author:
            session.author = str(payload["author"])[:60]
        return session

    def status(self, payload: dict) -> dict:
        session = self._session(payload) if payload.get("session") else None
        return self.service.status(session)

    def session_start(self, payload: dict) -> dict:
        session = self._session(payload)
        text = commands.session_start(self.service, session, str(payload.get("source") or "startup"), session.cwd)
        return {"context": text, "bound": session.bound}

    def prompt(self, payload: dict) -> dict:
        session = self._session(payload)
        text = str(payload.get("text") or "")
        chosen = commands.choose(self.service, session, text, session.cwd)
        if chosen is not None:
            return {"context": chosen, "command": True}
        return self.service.prompt(session, text)

    def command(self, payload: dict) -> dict:
        session = self._session(payload)
        return {"text": commands.run(self.service, session, str(payload.get("arguments") or ""), session.cwd)}

    # --- tools -----------------------------------------------------------------

    def _bound(self, payload: dict):
        if payload.get("graph"):
            session = self._session(payload)
            return session, self.service.graph(session.graph)
        return self.service.bound(str(payload.get("session") or ""), str(payload.get("cwd") or ""))

    def tool_search(self, payload: dict) -> dict:
        session, graph = self._bound(payload)
        arguments = payload.get("arguments") or {}
        return {"text": self.service.search(session, graph, str(arguments.get("query") or ""), _integer(arguments, "limit", 10))}

    def tool_neighborhood(self, payload: dict) -> dict:
        session, graph = self._bound(payload)
        arguments = payload.get("arguments") or {}
        return {"text": self.service.neighborhood(session, graph, str(arguments.get("node") or ""), _integer(arguments, "depth", 1))}

    def tool_remember(self, payload: dict) -> dict:
        return self._remember(payload, SOURCE_AGENT)

    def remember(self, payload: dict) -> dict:
        """The command line writes as a human unless it says otherwise."""
        source = str(payload.get("source") or SOURCE_HUMAN)
        if source not in SOURCES:
            raise Invalid(f"unknown source '{source}'")
        return self._remember(payload, source)

    def _remember(self, payload: dict, source: str) -> dict:
        session, graph = self._bound(payload)
        arguments = dict(payload.get("arguments") or {})
        statement = str(arguments.pop("statement", "") or "")
        results = self.service.remember(session, graph, statement, arguments, source=source)
        if not results:
            return {"text": "Nothing stored: no durable rule, decision or fact was found in the statement."}
        return {"text": "\n".join(result.summary() for result in results), "results": [r.to_dict() for r in results]}

    def tool_conflicts(self, payload: dict) -> dict:
        _, graph = self._bound(payload)
        return {"text": format_conflicts(graph)}

    def tool_resolve(self, payload: dict) -> dict:
        session, graph = self._bound(payload)
        arguments = payload.get("arguments") or {}
        return {"text": self.service.resolve(session, graph, _integer(arguments, "conflict"), _integer(arguments, "winner"))}

    def tool_forget(self, payload: dict) -> dict:
        session, graph = self._bound(payload)
        return {"text": self.service.forget(session, graph, _integer(payload.get("arguments") or {}, "statement"))}

    def tool_ontology(self, payload: dict) -> dict:
        _, graph = self._bound(payload)
        return {"text": commands.ontology_text(self.service, graph, with_guide=True)}

    def tool_read_document(self, payload: dict) -> dict:
        _, graph = self._bound(payload)
        arguments = payload.get("arguments") or {}
        return {"text": read_document(graph, str(arguments.get("key") or ""), str(arguments.get("section") or ""))}

    def tool_write_document(self, payload: dict) -> dict:
        session, graph = self._bound(payload)
        arguments = payload.get("arguments") or {}
        text = self.service.write_document(
            session, graph, str(arguments.get("key") or ""), str(arguments.get("text") or ""), str(arguments.get("node") or "")
        )
        return {"text": text}

    def tool_status(self, payload: dict) -> dict:
        session = self._session(payload)
        return {"text": commands.run(self.service, session, "status", session.cwd)}

    # --- administration ----------------------------------------------------------

    def load(self, payload: dict) -> dict:
        _, graph = self._bound(payload)
        return load_jsonl(graph, str(payload.get("path") or ""))

    def drain(self, payload: dict) -> dict:
        timeout = payload.get("timeout") or DRAIN_TIMEOUT_SECONDS
        if not isinstance(timeout, (int, float)):
            raise Invalid("'timeout' must be a number of seconds")
        done = self.service.drain(float(timeout), check=bool(payload.get("check", True)))
        return {"done": done, "queue": self.service.status()["queue"]}

    def shutdown(self, payload: dict) -> dict:
        threading.Thread(target=self._shutdown, name="shutdown", daemon=True).start()
        return {"stopping": True}


def _integer(arguments: dict, name: str, default: int | None = None) -> int:
    """A whole number from a request, written as a number or the way ids are shown (``#12``, ``C7``)."""
    value = arguments.get(name)
    if default is not None and value in (None, ""):
        return default
    try:
        return int(value) if isinstance(value, (int, float)) else int(str(value).strip().lstrip("#CcKk"))
    except (ValueError, OverflowError):
        raise Invalid(f"'{name}' must be a number") from None


class _Handler(BaseHTTPRequestHandler):
    api: Api
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:
        refusal = self._refusal()
        if refusal:
            self._send(403, {"error": refusal})
            return
        handler = self.api.routes.get(self.path.split("?", 1)[0])
        if handler is None:
            self._send(404, {"error": f"unknown path {self.path}"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY_BYTES:
                self._send(413, {"error": "request too large"})
                return
            payload = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, OSError) as error:
            self._send(400, {"error": f"invalid request: {error}"})
            return
        if not isinstance(payload, dict):
            self._send(400, {"error": "invalid request: the request body must be a JSON object"})
            return
        try:
            self._send(200, handler(payload))
        except NotFound as error:
            self._send(404, {"error": str(error)})
        except LlmError as error:
            self._send(502, {"error": f"The language model could not be reached: {error}"})
        except ContextGraphError as error:
            self._send(400, {"error": str(error)})
        except Exception as error:
            # Not foreseen, so a defect: it must leave a trace and must not pass for a refusal.
            log.exception("request %s failed", self.path)
            self._send(500, {"error": f"{type(error).__name__}: {error}"})

    def do_GET(self) -> None:
        self._send(405, {"error": "POST JSON to this service"})

    def _refusal(self) -> str:
        if self.headers.get("Origin"):
            return "requests from browsers are refused"
        if not (self.headers.get("Content-Type") or "").lower().startswith("application/json"):
            return "Content-Type must be application/json"
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        if host not in _LOCAL_HOSTS:
            return "this service only answers on 127.0.0.1"
        return ""

    def _send(self, status: int, body: dict) -> None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            pass  # the client went away

    def log_message(self, format: str, *args) -> None:
        log.debug("%s %s", self.address_string(), format % args)


def make_server(service: Service, port: int | None = None) -> ThreadingHTTPServer:
    """An HTTP server for the service on 127.0.0.1. ``server.shutdown()`` stops it."""
    handler = type("Handler", (_Handler,), {})
    server = ThreadingHTTPServer(("127.0.0.1", paths.port() if port is None else port), handler)
    server.daemon_threads = True
    handler.api = Api(service, server.shutdown)
    return server
