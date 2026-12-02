"""Where things live on disk. Standard library only: the hook imports this too."""

from __future__ import annotations

import os
import re
from pathlib import Path

from .errors import Invalid

GRAPH_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
REPO_FILE = ".contextgraph.yaml"
DEFAULT_PORT = 7438


def home() -> Path:
    """The ContextGraph home; ``CG_HOME`` overrides ``~/.contextgraph``."""
    override = os.environ.get("CG_HOME")
    return Path(override).expanduser() if override else Path.home() / ".contextgraph"


def port() -> int:
    try:
        return int(os.environ.get("CG_PORT", "") or DEFAULT_PORT)
    except ValueError:
        return DEFAULT_PORT


def config_file() -> Path:
    return home() / "config.yaml"


def graphs_dir() -> Path:
    return home() / "graphs"


def graph_dir(name: str) -> Path:
    if not GRAPH_NAME.match(name or ""):
        raise Invalid(f"invalid graph name {name!r} (allowed: letters, digits, '_', '.', '-'; max 64)")
    return graphs_dir() / name


def data_dir(name: str) -> Path:
    return graph_dir(name) / "data"


def sessions_dir() -> Path:
    return home() / "sessions"


def session_file(session_id: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", session_id or "")[:120] or "unknown"
    return sessions_dir() / f"{safe}.json"


def pending_file(session_id: str) -> Path:
    """Marker: the session was offered a choice of graphs; its next prompt may be the answer."""
    return session_file(session_id).with_suffix(".pending")


def run_dir() -> Path:
    return home() / "run"


def pid_file() -> Path:
    return run_dir() / "service.pid"


def log_file() -> Path:
    return run_dir() / "service.log"


def llm_cache_dir() -> Path:
    override = os.environ.get("CG_LLM_CACHE")
    return Path(override).expanduser() if override else home() / "cache" / "llm"


def model_cache_dir() -> Path:
    override = os.environ.get("CG_MODEL_CACHE")
    return Path(override).expanduser() if override else home() / "models"


def list_graphs() -> list[str]:
    root = graphs_dir()
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and GRAPH_NAME.match(p.name))


def find_repo_file(start: str | os.PathLike | None) -> Path | None:
    """The nearest ``.contextgraph.yaml`` at or above ``start``."""
    if not start:
        return None
    try:
        current = Path(start).expanduser().resolve()
    except OSError:
        return None
    for folder in (current, *current.parents):
        candidate = folder / REPO_FILE
        if candidate.is_file():
            return candidate
    return None
