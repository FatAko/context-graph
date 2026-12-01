"""Sessions: which graph and focus a Claude Code session uses.

The binding is persisted as a small JSON file so that the hook and the status
line can read it without the service, and so that a binding survives a
service restart. What the session has already been shown is kept in memory
only - it mirrors the session's context window, which the service cannot see.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field

from .. import paths
from ..reader import SessionMemory


@dataclass(slots=True)
class Session:
    id: str
    graph: str | None = None
    #: Explicit focus (node id); None means the graph's default focus.
    focus: str | None = None
    focus_label: str = ""
    cwd: str = ""
    #: The repository file this binding came from, if any.
    repo_file: str = ""
    author: str = ""
    #: Routing variables of the session's own environment, for ``provider: auto``.
    routing: dict[str, str] = field(default_factory=dict)
    bound_at: float = 0.0
    last_seen: float = 0.0
    memory: SessionMemory = field(default_factory=SessionMemory)
    #: Graph names offered by a bare ``/context-graph``; the next prompt may pick one.
    choices: list[str] = field(default_factory=list)
    #: Sessions of the command line are never persisted.
    transient: bool = False

    @property
    def bound(self) -> bool:
        return self.graph is not None


class Sessions:
    """All known sessions, loaded from disk on first use."""

    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def get(self, session_id: str) -> Session:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                session = self._load(session_id)
                self._sessions[session_id] = session
            session.last_seen = time.time()
            return session

    def latest_in(self, cwd: str) -> Session | None:
        """The most recently active bound session started in a directory - a fallback for
        clients that do not know their session id."""
        with self._lock:
            matching = [s for s in self._sessions.values() if s.bound and s.cwd == cwd]
            return max(matching, key=lambda s: s.last_seen, default=None)

    def bound(self) -> list[Session]:
        with self._lock:
            return [s for s in self._sessions.values() if s.bound]

    def save(self, session: Session) -> None:
        """Persist the binding (or remove the file if the session is unbound)."""
        if session.transient:
            return
        path = paths.session_file(session.id)
        if not session.bound:
            path.unlink(missing_ok=True)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "graph": session.graph,
            "focus": session.focus,
            "focus_label": session.focus_label,
            "cwd": session.cwd,
            "repo_file": session.repo_file,
            "author": session.author,
            "routing": session.routing,
            "bound_at": session.bound_at,
        }
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)

    @staticmethod
    def offer(session: Session, choices: list[str]) -> None:
        """Remember (or withdraw) a choice of graphs; the marker tells the hook to forward the next prompt."""
        session.choices = list(choices)
        if session.transient:
            return
        marker = paths.pending_file(session.id)
        if choices:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch()
        else:
            marker.unlink(missing_ok=True)

    @staticmethod
    def _load(session_id: str) -> Session:
        session = Session(id=session_id)
        try:
            data = json.loads(paths.session_file(session_id).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return session
        if isinstance(data, dict) and data.get("graph"):
            session.graph = data["graph"]
            session.focus = data.get("focus") or None
            session.focus_label = data.get("focus_label") or ""
            session.cwd = data.get("cwd") or ""
            session.repo_file = data.get("repo_file") or ""
            session.author = data.get("author") or ""
            session.routing = {str(k): str(v) for k, v in (data.get("routing") or {}).items()}
            session.bound_at = float(data.get("bound_at") or 0.0)
        return session

    def prune(self, max_age_days: float = 30.0) -> int:
        """Remove binding files of sessions that have not been seen for a long time."""
        folder, removed = paths.sessions_dir(), 0
        if not folder.is_dir():
            return 0
        horizon = time.time() - max_age_days * 86400
        for file in folder.glob("*.json"):
            try:
                if file.stat().st_mtime < horizon:
                    file.unlink()
                    removed += 1
            except OSError:
                continue
        return removed
