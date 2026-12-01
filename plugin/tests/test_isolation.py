"""The isolation guard must work before anything else is trusted."""

from __future__ import annotations

import os
import socket
import sqlite3
import subprocess
from pathlib import Path

import numpy as np
import pytest

import conftest
from conftest import (
    PRODUCTION_PORT,
    REAL_HOME,
    VIOLATIONS,
    LlmForbidden,
    NetworkForbidden,
    RealHomeTouched,
    fake_embed,
)


@pytest.fixture
def expect_violation():
    """Run a block that must trip the guard, then forget the recorded violation."""

    class _Expect:
        def __call__(self, kind):
            return pytest.raises(kind)

    before = len(VIOLATIONS)
    yield _Expect()
    del VIOLATIONS[before:]


def test_environment_is_redirected():
    home = Path(os.environ["CG_HOME"])
    assert home != REAL_HOME and REAL_HOME not in home.parents
    assert int(os.environ["CG_PORT"]) != PRODUCTION_PORT
    assert os.environ["CG_EMBEDDER"] == "hash"
    assert os.environ["HF_HUB_OFFLINE"] == "1"


def test_real_home_is_blocked_for_files(expect_violation):
    with expect_violation(RealHomeTouched):
        open(REAL_HOME / "config.yaml")  # noqa: SIM115
    with expect_violation(RealHomeTouched):
        os.listdir(REAL_HOME)
    with expect_violation(RealHomeTouched):
        os.mkdir(REAL_HOME / "graphs")


def test_real_home_is_blocked_for_sqlite(expect_violation):
    with expect_violation(RealHomeTouched):
        sqlite3.connect(str(REAL_HOME / "graphs" / "x" / "data" / "graph.db"))


def test_tilde_and_symlink_paths_are_resolved(expect_violation, tmp_path):
    with expect_violation(RealHomeTouched):
        open(os.path.expanduser("~/.contextgraph/settings.yaml"))  # noqa: SIM115
    link = tmp_path / "link"
    os.symlink(REAL_HOME.parent, link)
    with expect_violation(RealHomeTouched):
        open(link / ".contextgraph" / "config.yaml")  # noqa: SIM115


def test_non_local_network_is_blocked(expect_violation):
    with expect_violation(NetworkForbidden), socket.socket() as sock:
        sock.settimeout(0.2)
        sock.connect(("192.0.2.1", 80))


def test_production_port_is_blocked(expect_violation):
    with expect_violation(NetworkForbidden), socket.socket() as sock:
        sock.settimeout(0.2)
        sock.connect(("127.0.0.1", PRODUCTION_PORT))


def test_localhost_is_allowed():
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        with socket.socket() as client:
            client.connect(server.getsockname())


def test_claude_subprocess_is_blocked(expect_violation):
    with expect_violation(LlmForbidden):
        subprocess.run(["claude", "-p", "hi"], check=False)
    with expect_violation(LlmForbidden):
        subprocess.Popen(["/usr/local/bin/claude", "--version"])


def test_violation_is_not_swallowed_by_except_exception(expect_violation):
    def retrying():
        for _ in range(3):
            try:
                subprocess.run(["claude", "-p", "hi"], check=False)
            except Exception:  # the guard must pass straight through this
                continue

    with expect_violation(LlmForbidden):
        retrying()


def test_other_subprocesses_are_allowed():
    done = subprocess.run(["true"], check=False)
    assert done.returncode == 0


def test_fake_embedder_is_deterministic_and_normalized():
    a = fake_embed(["Use four spaces", "use FOUR spaces", "completely different words here"])
    assert a.shape == (3, conftest.DIM) and a.dtype == np.float32
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)
    assert np.allclose(a[0], a[1])
    assert float(a[0] @ a[2]) < 0.3
    assert np.allclose(a, fake_embed(["Use four spaces", "use FOUR spaces", "completely different words here"]))


def test_fake_embedder_shares_words():
    a, b, c = fake_embed(["status of the importer", "importer status", "weather tomorrow"])
    assert float(a @ b) > float(a @ c) + 0.3


def test_a_service_embedder_never_loads_the_model_on_demand():
    from contextgraph.embedding import EmbeddingUnavailable, FastEmbedder

    embedder = FastEmbedder(on_demand=False)
    with pytest.raises(EmbeddingUnavailable, match="still loading"):
        embedder.embed(["a prompt must not wait for a download"])
    assert embedder.embed([]).shape == (0, embedder.dim)
