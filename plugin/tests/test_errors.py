"""One error hierarchy: what the code refuses on purpose can be told from a defect."""

from __future__ import annotations

import ast
import importlib
import pkgutil
from pathlib import Path

import contextgraph
from contextgraph.errors import ContextGraphError, Invalid, NotFound

SOURCE = Path(contextgraph.__file__).resolve().parent
BUILTIN_ERRORS = {"Exception", "ValueError", "LookupError", "KeyError", "IndexError", "TypeError", "RuntimeError"}
#: The only places that raise a builtin exception, and why that is right there.
BUILTIN_RAISES = {
    ("llm.py", "parse_json"),  # a parser's ValueError; ``Llm.ask_json`` turns it into an LlmError
    ("store/vectors.py", "add"),  # a vector of the wrong size is a defect of the caller
}


def test_every_exception_of_the_package_is_a_contextgraph_error():
    classes = set()
    for module in pkgutil.walk_packages(contextgraph.__path__, "contextgraph."):
        for value in vars(importlib.import_module(module.name)).values():
            if isinstance(value, type) and issubclass(value, Exception) and value.__module__.startswith("contextgraph."):
                classes.add(value)
    assert {NotFound, Invalid} < classes and len(classes) >= 10
    assert [cls.__name__ for cls in classes if not issubclass(cls, ContextGraphError)] == []


def test_refusals_are_never_raised_as_builtin_exceptions():
    """The HTTP layer answers a builtin exception as a defect (500, logged): a refusal must not be one."""
    found = set()
    for file in SOURCE.rglob("*.py"):
        for function in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if not isinstance(function, ast.FunctionDef):
                continue
            for node in ast.walk(function):
                raised = node.exc if isinstance(node, ast.Raise) else None
                name = raised.func if isinstance(raised, ast.Call) else raised
                if isinstance(name, ast.Name) and name.id in BUILTIN_ERRORS:
                    found.add((file.relative_to(SOURCE).as_posix(), function.name))
    assert found == BUILTIN_RAISES
