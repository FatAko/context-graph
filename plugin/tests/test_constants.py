"""What is fixed has one source. Everything that has to repeat it is held to that source here."""

from __future__ import annotations

import ast
import json
import tomllib
from pathlib import Path

import contextgraph
from contextgraph import mcp_stdio
from contextgraph.config import Ontology
from contextgraph.config.settings import FOCUS_MODES, FREE_ASPECTS, PROVIDERS
from contextgraph.config.yamlfile import schema
from contextgraph.constants import (
    ACTIVITY_NAMES,
    CARDINALITIES,
    KINDS,
    LIFECYCLE_STATES,
    MODALITIES,
    NEIGHBORHOOD_MAX_DEPTH,
    SEARCH_MAX_STATEMENTS,
    VALUE_TYPES,
)
from contextgraph.extraction import system_prompt
from contextgraph.service.commands import SUBCOMMANDS

PLUGIN = Path(__file__).resolve().parent.parent


def test_schemas_tools_and_prompt_repeat_the_vocabularies_of_the_constants():
    ontology = schema("ontology")
    aspect = ontology["$defs"]["aspect"]["properties"]
    assert tuple(aspect["cardinality"]["enum"]) == CARDINALITIES
    assert tuple(aspect["value_type"]["enum"]) == VALUE_TYPES
    assert tuple(aspect["kind"]["enum"]) == KINDS
    assert tuple(aspect["activities"]["items"]["enum"]) == ACTIVITY_NAMES
    assert tuple(ontology["properties"]["lifecycle"]["properties"]) == LIFECYCLE_STATES

    config, settings = schema("config"), schema("settings")
    behavior = config["$defs"]["behavior"]["properties"]
    assert tuple(config["properties"]["provider"]["enum"]) == tuple(settings["properties"]["provider"]["enum"]) == PROVIDERS
    assert tuple(behavior["free_aspects"]["enum"]) == FREE_ASPECTS and tuple(behavior["focus_mode"]["enum"]) == FOCUS_MODES
    # config.yaml gives defaults for what settings.yaml sets: both describe the same fields.
    assert {name: settings["properties"][name] for name in behavior} == behavior

    tools = {tool["name"]: tool["inputSchema"]["properties"] for tool in mcp_stdio.TOOLS}
    remember = tools["cg_remember"]
    assert tuple(remember["kind"]["enum"]) == KINDS
    assert tuple(remember["modality"]["enum"]) == MODALITIES
    assert tuple(remember["activity"]["enum"]) == ACTIVITY_NAMES
    assert tools["cg_search"]["limit"]["maximum"] == SEARCH_MAX_STATEMENTS
    assert tools["cg_neighborhood"]["depth"]["maximum"] == NEIGHBORHOOD_MAX_DEPTH

    prompt = system_prompt(Ontology(types={}))
    assert all(f'"{word}"' in prompt for word in (*KINDS, *MODALITIES)) and all(f"{name}: " in prompt for name in ACTIVITY_NAMES)


def test_the_version_is_the_same_wherever_it_is_written():
    project = tomllib.loads((PLUGIN / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    manifest = json.loads((PLUGIN / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))["version"]
    assert contextgraph.__version__ == project == manifest


def test_the_command_line_reaches_every_command_of_a_bound_graph():
    """``bin/cg`` cannot import the service, so it lists the commands it forwards; the list must not fall behind."""
    script = ast.parse((PLUGIN / "bin" / "cg").read_text(encoding="utf-8"))
    forwarded = next(
        ast.literal_eval(node.value)
        for node in script.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "GRAPH_COMMANDS"
    )
    session_only = {"new", "unbind"}  # `cg new` creates a graph; the command line has no session to unbind
    assert set(forwarded) == set(SUBCOMMANDS) - session_only
