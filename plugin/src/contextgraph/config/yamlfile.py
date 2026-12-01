"""YAML files with line numbers, duplicate-key detection and JSON-Schema validation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator

from .problems import Path_, Problem, field_name


@dataclass(slots=True)
class Located:
    """Parsed YAML plus the line each value came from."""

    file: str
    data: Any
    lines: dict[Path_, int] = field(default_factory=dict)
    problems: list[Problem] = field(default_factory=list)

    def line(self, path: Path_) -> int:
        """The line of ``path`` or of its nearest known ancestor."""
        probe = tuple(path)
        while probe and probe not in self.lines:
            probe = probe[:-1]
        return self.lines.get(probe, 1)

    def problem(self, path: Path_, message: str) -> Problem:
        return Problem(self.file, self.line(path), field_name(path), message)


def parse(text: str, file: str) -> Located:
    """Parse YAML text. Syntax errors and duplicate keys become problems, never exceptions."""
    located = Located(file=file, data=None)
    loader = yaml.SafeLoader(text)
    try:
        root = loader.get_single_node()
        if root is not None:
            located.data = _build(loader, root, (), located)
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        line = mark.line + 1 if mark else 1
        reason = getattr(error, "problem", None) or str(error)
        located.problems.append(Problem(file, line, "", f"invalid YAML: {reason}"))
        located.data = None
    finally:
        loader.dispose()
    return located


def load(path: Path, file: str | None = None) -> Located:
    name = file or path.name
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return Located(file=name, data=None, problems=[Problem(name, 0, "", f"file not found: {path}")])
    except (OSError, UnicodeDecodeError) as error:
        return Located(file=name, data=None, problems=[Problem(name, 0, "", f"cannot read file: {error}")])
    return parse(text, name)


def _build(loader: yaml.SafeLoader, node: yaml.Node, path: Path_, located: Located) -> Any:
    located.lines.setdefault(path, node.start_mark.line + 1)
    if isinstance(node, yaml.MappingNode):
        out: dict[str, Any] = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=True)
            line = key_node.start_mark.line + 1
            if not isinstance(key, str):
                located.problems.append(
                    Problem(located.file, line, field_name(path), f"key {key!r} must be a string; quote it")
                )
                key = str(key)
            child = (*path, key)
            if key in out:
                located.problems.append(Problem(located.file, line, field_name(child), "duplicate key"))
                continue
            located.lines[child] = line
            out[key] = _build(loader, value_node, child, located)
        return out
    if isinstance(node, yaml.SequenceNode):
        return [_build(loader, item, (*path, index), located) for index, item in enumerate(node.value)]
    return loader.construct_object(node, deep=True)


@cache
def schema(name: str) -> dict:
    """The packaged JSON Schema ``<name>.schema.json``."""
    source = resources.files("contextgraph.config").joinpath("schemas", f"{name}.schema.json")
    return json.loads(source.read_text(encoding="utf-8"))


@cache
def _validator(name: str) -> Draft202012Validator:
    return Draft202012Validator(schema(name))


def check_schema(located: Located, schema_name: str) -> list[Problem]:
    """Structural problems of a parsed file. Unknown fields are errors, never ignored."""
    if located.problems:
        return list(located.problems)
    if located.data is None:
        return [Problem(located.file, 1, "", "file is empty")]
    problems: list[Problem] = []
    for error in _validator(schema_name).iter_errors(located.data):
        problems.extend(_explain(located, error))
    problems.sort(key=lambda p: (p.line, p.field, p.message))
    return problems


def _explain(located: Located, error) -> list[Problem]:
    path: Path_ = tuple(error.absolute_path)
    rule, expected, instance = error.validator, error.validator_value, error.instance
    if "propertyNames" in error.absolute_schema_path:
        # The failing instance is a key; point at that key, not at the mapping holding it.
        return [located.problem((*path, str(instance)), f"invalid name {instance!r} (must match {expected})")]
    if rule == "additionalProperties" and isinstance(instance, dict):
        known = set(error.schema.get("properties", {}))
        return [located.problem((*path, key), "unknown field") for key in instance if key not in known]
    if rule == "required":
        missing = [key for key in expected if not isinstance(instance, dict) or key not in instance]
        return [located.problem(path, f"missing required field '{key}'") for key in missing]
    if rule == "type":
        return [located.problem(path, f"must be of type {_type_name(expected)}, not {_type_name(_json_type(instance))}")]
    if rule == "enum":
        return [located.problem(path, f"must be one of {', '.join(map(str, expected))} (found {instance!r})")]
    if rule == "const":
        return [located.problem(path, f"must be {expected!r} (found {instance!r})")]
    if rule == "pattern":
        return [located.problem(path, f"{instance!r} does not match {expected}")]
    if rule in ("minLength", "minItems", "minProperties"):
        return [located.problem(path, "must not be empty")]
    if rule in ("minimum", "maximum"):
        return [located.problem(path, f"must be {'at least' if rule == 'minimum' else 'at most'} {expected} (found {instance!r})")]
    if rule == "not":
        return [located.problem(path, f"{instance!r} is an alias; use the full model id")]
    return [located.problem(path, error.message)]


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    return "object"


def _type_name(expected: Any) -> str:
    names = {"object": "mapping", "array": "list", "string": "text", "boolean": "true/false"}
    if isinstance(expected, list):
        return " or ".join(names.get(e, e) for e in expected)
    return names.get(expected, str(expected))
