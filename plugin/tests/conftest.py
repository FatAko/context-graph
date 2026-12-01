"""Test configuration: isolation guard first, then shared fixtures.

The guard is installed before the package under test is imported. It aborts any
test that

* touches the real ContextGraph home (``~/.contextgraph``),
* opens a network connection to anything but localhost, or to the production port,
* starts ``claude`` as a subprocess.

Violations raise exceptions derived from ``BaseException`` so that retry loops
or broad ``except Exception`` handlers in the code under test cannot swallow
them. Every violation is also recorded and fails the test session.
"""

from __future__ import annotations

import os
import socket
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

# --------------------------------------------------------------------------
# 1. Redirect every location the package could touch, before importing it.
# --------------------------------------------------------------------------

REAL_HOME = Path(os.path.realpath(os.path.expanduser("~/.contextgraph")))
PRODUCTION_PORT = 7438

_SESSION_TMP = tempfile.TemporaryDirectory(prefix="cg-tests-")
TEST_HOME = Path(os.path.realpath(_SESSION_TMP.name)) / "home"
TEST_HOME.mkdir(parents=True)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


os.environ["CG_HOME"] = str(TEST_HOME)
os.environ["CG_PORT"] = str(_free_port())
os.environ["CG_MODEL_CACHE"] = str(TEST_HOME / "models")
os.environ["CG_EMBEDDER"] = "hash"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.pop("CG_INTERNAL", None)


# --------------------------------------------------------------------------
# 2. The guard itself.
# --------------------------------------------------------------------------


class IsolationViolation(BaseException):
    """Base class; BaseException on purpose (see module docstring)."""


class RealHomeTouched(IsolationViolation):
    pass


class NetworkForbidden(IsolationViolation):
    pass


class LlmForbidden(IsolationViolation):
    pass


VIOLATIONS: list[str] = []

_PATH_EVENTS = {
    "open",
    "os.mkdir",
    "os.remove",
    "os.rmdir",
    "os.rename",
    "os.replace",
    "os.listdir",
    "os.scandir",
    "os.chmod",
    "os.truncate",
    "os.symlink",
    "os.link",
    "os.utime",
    "shutil.rmtree",
    "shutil.copyfile",
    "shutil.move",
    "sqlite3.connect",
}
_LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}


def _inside_real_home(candidate: object) -> bool:
    if isinstance(candidate, bytes):
        candidate = os.fsdecode(candidate)
    if not isinstance(candidate, (str, os.PathLike)):
        return False
    text = os.fspath(candidate)
    if isinstance(text, bytes):
        text = os.fsdecode(text)
    if text.startswith("file:"):
        text = text[5:].split("?", 1)[0]
    if not text or text == ":memory:":
        return False
    try:
        resolved = Path(os.path.realpath(os.path.expanduser(text)))
    except (OSError, ValueError):
        return False
    return resolved == REAL_HOME or REAL_HOME in resolved.parents


def _violation(kind: type[IsolationViolation], message: str) -> None:
    VIOLATIONS.append(f"{kind.__name__}: {message}")
    raise kind(message)


def _guard(event: str, args: tuple) -> None:
    if event in _PATH_EVENTS:
        for arg in args[:2]:
            if _inside_real_home(arg):
                _violation(RealHomeTouched, f"{event} on {arg!r} touches the real ContextGraph home")
    elif event == "socket.connect":
        address = args[1] if len(args) > 1 else None
        if isinstance(address, tuple) and len(address) >= 2:
            host, port = str(address[0]), address[1]
            if host not in _LOCAL_HOSTS:
                _violation(NetworkForbidden, f"connection to {host}:{port} is not localhost")
            if port == PRODUCTION_PORT:
                _violation(NetworkForbidden, f"connection to the production port {port}")
    elif event == "subprocess.Popen":
        executable, argv = args[0], args[1]
        words = [str(executable)] if executable else []
        if isinstance(argv, (list, tuple)):
            words += [str(a) for a in argv[:1]]
        elif argv:
            words.append(str(argv).split()[0] if str(argv).split() else "")
        if any(os.path.basename(w) == "claude" for w in words if w):
            _violation(LlmForbidden, "tests must not start the claude CLI")


sys.addaudithook(_guard)


@pytest.fixture(autouse=True)
def _isolated():
    """Fail the running test if the guard recorded a violation during it."""
    before = len(VIOLATIONS)
    yield
    new = VIOLATIONS[before:]
    if new:
        pytest.fail("isolation guard: " + "; ".join(new), pytrace=False)


def pytest_sessionfinish(session, exitstatus):
    if VIOLATIONS and session.exitstatus == 0:
        session.exitstatus = 1


# --------------------------------------------------------------------------
# 3. Shared fixtures. The package is imported only now, after the guard is active.
# --------------------------------------------------------------------------

from contextgraph.embedding import HashEmbedder  # noqa: E402
from contextgraph.graph import Graph  # noqa: E402
from contextgraph.store import SQLiteStore  # noqa: E402

DIM = HashEmbedder.dim
_EMBEDDER = HashEmbedder()


def fake_embed(texts: list[str]) -> np.ndarray:
    """Deterministic offline embeddings: the sum of one hash-seeded vector per word, normalized."""
    return _EMBEDDER.embed(texts)


@pytest.fixture
def embed():
    return fake_embed


@pytest.fixture
def cg_home(tmp_path, monkeypatch) -> Path:
    """A fresh, empty ContextGraph home for one test."""
    home = tmp_path / "cg-home"
    home.mkdir()
    monkeypatch.setenv("CG_HOME", str(home))
    return home


@pytest.fixture
def graph(cg_home):
    """The Northstar example graph from ``helpers``: validated files, an in-memory store."""
    from helpers import write_graph

    write_graph()
    opened = Graph.open("northstar", embedder=HashEmbedder(), store=SQLiteStore(":memory:"))
    yield opened
    opened.close()
