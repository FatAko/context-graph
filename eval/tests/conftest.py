"""Test configuration of the evaluation code.

Run from the plugin folder, in the plugin's environment::

    uv run pytest ../eval/tests -q

The isolation guard is the plugin's own (``plugin/tests/conftest.py``): it is loaded
from there, so there is one definition of what a test may touch - never the real
ContextGraph home, never the network, never ``claude``. The evaluation tests are a
suite of their own and are not collected by the plugin's ``uv run pytest``.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PLUGIN_TESTS = REPO / "plugin" / "tests"


def _plugin_guard():
    """The plugin's test configuration as a module. Importing it installs the guard and
    points every location the product could touch at a temporary home."""
    spec = importlib.util.spec_from_file_location("contextgraph_test_guard", PLUGIN_TESTS / "conftest.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_guard = _plugin_guard()
# Fixtures and hooks are found by name in this module: these make the guard fail a test.
_isolated = _guard._isolated
pytest_sessionfinish = _guard.pytest_sessionfinish

for folder in (PLUGIN_TESTS, REPO / "eval", REPO / "paper"):
    sys.path.insert(0, str(folder))

# No test may write to the evaluation's real records or its cache of model answers.
_SCRATCH = _guard.TEST_HOME.parent / "evaluation"
os.environ["CGEVAL_DIR"] = str(_SCRATCH)
os.environ["CG_LLM_CACHE"] = str(_SCRATCH / "llm-cache")


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    """A fresh, empty ContextGraph home for one test."""
    folder = tmp_path / "home"
    folder.mkdir()
    monkeypatch.setenv("CG_HOME", str(folder))
    return folder


@pytest.fixture
def records(tmp_path, monkeypatch) -> Path:
    """An empty folder of records (with room for kept graphs beside it) for one test."""
    monkeypatch.setenv("CGEVAL_DIR", str(tmp_path / "evaluation"))
    folder = tmp_path / "evaluation" / "results"
    folder.mkdir(parents=True)
    return folder
