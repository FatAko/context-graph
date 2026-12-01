"""The claude -p wrapper: provider environment per call, cache, retries, JSON parsing. No real CLI."""

from __future__ import annotations

import json
import subprocess

import pytest

from contextgraph.client import is_routing_variable
from contextgraph.config.settings import GlobalConfig, Models
from contextgraph.llm import Llm, LlmError, parse_json, route
from helpers import ScriptedLlm

BASE = {
    "PATH": "/usr/bin",
    "HOME": "/Users/x",
    "CLAUDECODE": "1",
    "CLAUDE_CODE_SESSION_ID": "abc",
    "CLAUDE_CODE_MESSAGING_SOCKET": "/tmp/sock",
    "CLAUDE_PLUGIN_ROOT": "/plugin",
}
CONFIG = GlobalConfig(
    vertex_project="my-gcp",
    vertex_region="eu",
    models={
        "subscription": Models("claude-haiku-5-5", "claude-sonnet-5-5"),
        "vertex": Models("claude-haiku-5-5@v", "claude-haiku-5-5@v"),
    },
)


# --- provider environment per call --------------------------------------------------


def test_every_call_is_marked_internal_and_loses_session_variables():
    for provider in ("auto", "subscription", "vertex"):
        env = route(provider, CONFIG, base=BASE).environment
        assert env["CG_INTERNAL"] == "1" and env["PATH"] == "/usr/bin" and env["HOME"] == "/Users/x"
        assert not {"CLAUDECODE", "CLAUDE_CODE_SESSION_ID", "CLAUDE_CODE_MESSAGING_SOCKET", "CLAUDE_PLUGIN_ROOT"} & set(env)


def test_vertex_forces_vertex_with_project_and_region():
    base = {**BASE, "CLAUDE_CODE_USE_BEDROCK": "1", "CLOUD_ML_REGION": "us-east5"}
    chosen = route("vertex", CONFIG, base=base, caller={"CLAUDE_CODE_USE_VERTEX": ""})
    env = chosen.environment
    assert chosen.provider == "vertex"
    assert (env["CLAUDE_CODE_USE_VERTEX"], env["ANTHROPIC_VERTEX_PROJECT_ID"], env["CLOUD_ML_REGION"]) == ("1", "my-gcp", "eu")
    assert "CLAUDE_CODE_USE_BEDROCK" not in env
    assert (chosen.extract_model, chosen.check_model) == ("claude-haiku-5-5@v", "claude-haiku-5-5@v")


def test_vertex_without_a_project_is_an_error_but_may_inherit_one():
    with pytest.raises(LlmError, match=r"needs vertex\.project"):
        route("vertex", GlobalConfig(), base=BASE)
    env = route("vertex", GlobalConfig(), base={**BASE, "ANTHROPIC_VERTEX_PROJECT_ID": "inherited", "CLOUD_ML_REGION": "global"}).environment
    assert (env["ANTHROPIC_VERTEX_PROJECT_ID"], env["CLOUD_ML_REGION"]) == ("inherited", "global")


def test_subscription_removes_every_other_way_in():
    base = {
        **BASE,
        "CLAUDE_CODE_USE_VERTEX": "1",
        "ANTHROPIC_VERTEX_PROJECT_ID": "p",
        "CLOUD_ML_REGION": "eu",
        "VERTEX_REGION_CLAUDE_HAIKU_5_5": "us",
        "CLAUDE_CODE_USE_BEDROCK": "1",
        "ANTHROPIC_API_KEY": "k",
        "ANTHROPIC_AUTH_TOKEN": "t",
    }
    chosen = route("subscription", CONFIG, base=base, caller={"CLAUDE_CODE_USE_VERTEX": "1"})
    assert chosen.provider == "subscription"
    assert not [name for name in chosen.environment if "VERTEX" in name or "BEDROCK" in name or name.startswith("ANTHROPIC_")]
    assert (chosen.extract_model, chosen.check_model) == ("claude-haiku-5-5", "claude-sonnet-5-5")


def test_auto_follows_the_calling_session_not_the_service():
    # The service was started by a Vertex session; the caller uses the subscription.
    service = {**BASE, "CLAUDE_CODE_USE_VERTEX": "1", "ANTHROPIC_VERTEX_PROJECT_ID": "old", "VERTEX_REGION_CLAUDE_X": "us"}
    plain = route("auto", CONFIG, base=service, caller={})
    assert plain.provider == "subscription" and plain.extract_model == "claude-haiku-5-5"
    assert not [name for name in plain.environment if "VERTEX" in name]
    # And the other way round.
    caller = {
        "CLAUDE_CODE_USE_VERTEX": "1",
        "ANTHROPIC_VERTEX_PROJECT_ID": "callers-project",
        "CLOUD_ML_REGION": "global",
        "GOOGLE_APPLICATION_CREDENTIALS": "/keys/sa.json",
        "ANTHROPIC_API_KEY": "must-not-pass",
        "PATH": "/evil",
    }
    vertex = route("auto", CONFIG, base=BASE, caller=caller)
    env = vertex.environment
    assert vertex.provider == "vertex" and vertex.extract_model == "claude-haiku-5-5@v"
    assert (env["ANTHROPIC_VERTEX_PROJECT_ID"], env["CLOUD_ML_REGION"]) == ("callers-project", "global")
    assert env["GOOGLE_APPLICATION_CREDENTIALS"] == "/keys/sa.json"
    assert "ANTHROPIC_API_KEY" not in env and env["PATH"] == "/usr/bin"  # only routing variables are taken over


def test_auto_keeps_api_keys_of_the_service_environment():
    env = route("auto", CONFIG, base={**BASE, "ANTHROPIC_API_KEY": "k"}).environment
    assert env["ANTHROPIC_API_KEY"] == "k"


def test_unknown_provider_and_routing_variable_names():
    with pytest.raises(LlmError, match="unknown provider"):
        route("bedrock", CONFIG, base=BASE)
    assert is_routing_variable("CLAUDE_CODE_USE_VERTEX") and is_routing_variable("VERTEX_REGION_CLAUDE_HAIKU_5_5")
    assert not is_routing_variable("ANTHROPIC_API_KEY") and not is_routing_variable("PATH")


# --- the call itself -------------------------------------------------------------------


def test_command_line_and_environment_of_a_call(tmp_path):
    llm = ScriptedLlm(lambda prompt, system: "pong", tmp_path)
    reply = llm.ask("ping", system="Be brief.", model="claude-haiku-5-5", environment={"CG_INTERNAL": "1"})
    command, prompt, environment = llm.seen[0]
    assert reply.text == "pong" and not reply.cached and prompt == "ping"
    assert command[1] == "-p" and "ping" not in command  # the prompt travels on stdin
    assert command[command.index("--model") + 1] == "claude-haiku-5-5"
    assert command[command.index("--tools") + 1] == ""
    assert command[command.index("--system-prompt") + 1] == "Be brief."
    for flag in ("--disable-slash-commands", "--no-session-persistence", "--strict-mcp-config", "--safe-mode"):
        assert flag in command
    assert command[command.index("--output-format") + 1] == "json"
    assert environment == {"CG_INTERNAL": "1"}
    assert llm.statistics() == {"calls": 1, "cache_hits": 0, "cost_usd": 0.001, "last_error": None}


def test_identical_calls_are_served_from_the_cache(tmp_path):
    llm = ScriptedLlm(lambda prompt, system: f"answer to {prompt}", tmp_path)
    arguments = {"system": "s", "model": "m", "environment": {}}
    first = llm.ask("a", **arguments)
    second = llm.ask("a", **arguments)
    other_model = llm.ask("a", system="s", model="m2", environment={})
    assert (first.text, second.text, second.cached, other_model.cached) == ("answer to a", "answer to a", True, False)
    assert len(llm.seen) == 2 and llm.cache_hits == 1
    fresh = ScriptedLlm(lambda prompt, system: "never called", tmp_path)
    assert fresh.ask("a", **arguments).text == "answer to a" and fresh.seen == []


def test_transient_failures_are_retried_with_backoff(tmp_path):
    outcomes = iter(
        [
            (1, "", "overloaded"),
            (0, json.dumps({"type": "result", "is_error": True, "result": "rate limited"}), ""),
            (0, json.dumps({"type": "result", "is_error": False, "result": "ok"}), ""),
        ]
    )
    waits = []
    llm = Llm(runner=lambda *args: next(outcomes), cache_dir=tmp_path, sleep=waits.append)
    assert llm.ask("p", system="s", model="m", environment={}).text == "ok"
    assert waits == [3.0, 6.0] and llm.last_error is None


def test_giving_up_raises_and_remembers_the_reason(tmp_path):
    llm = Llm(runner=lambda *args: (1, "", "boom"), cache_dir=tmp_path, sleep=lambda s: None)
    with pytest.raises(LlmError, match="boom"):
        llm.ask("p", system="s", model="m", environment={})
    assert llm.last_error == "exit code 1: boom" and llm.calls == 0

    def timeout(*args):
        raise subprocess.TimeoutExpired("claude", 180)

    with pytest.raises(LlmError, match="no answer within"):
        Llm(runner=timeout, cache_dir=tmp_path, sleep=lambda s: None).ask("p", system="s", model="m", environment={})

    def missing(*args):
        raise FileNotFoundError("claude")

    attempts = []
    llm = Llm(runner=lambda *args: attempts.append(1) or missing(), cache_dir=tmp_path, sleep=lambda s: None)
    with pytest.raises(LlmError, match="not found on PATH"):
        llm.ask("p", system="s", model="m", environment={})
    assert len(attempts) == 1  # retrying cannot help


def test_event_list_output_is_understood(tmp_path):
    events = [{"type": "system"}, {"type": "result", "is_error": False, "result": "fine", "total_cost_usd": 0.5}]
    llm = Llm(runner=lambda *args: (0, json.dumps(events), ""), cache_dir=tmp_path)
    assert llm.ask("p", system="s", model="m", environment={}).cost_usd == 0.5


# --- JSON ----------------------------------------------------------------------------


def test_parse_json_finds_json_in_prose_and_fences():
    assert parse_json('[{"a": 1}]') == [{"a": 1}]
    assert parse_json('Here you go:\n```json\n[{"a": 1}]\n```\nDone.') == [{"a": 1}]
    assert parse_json('```\n{"a": [1, 2]}\n```') == {"a": [1, 2]}
    assert parse_json('The list [{"a": {"b": 1}}] it is') == [{"a": {"b": 1}}]
    assert parse_json('Sure. {"a": 1} is the answer') == {"a": 1}
    assert parse_json("[]") == []
    for broken in ("no json here", "[1, 2", ""):
        with pytest.raises(ValueError):
            parse_json(broken)


def test_ask_json_reminds_once_then_gives_up(tmp_path):
    answers = iter(["I think the answer is yes.", '[{"nr": 1}]'])
    llm = ScriptedLlm(lambda prompt, system: next(answers), tmp_path)
    assert llm.ask_json("p", system="s", model="m", environment={}) == [{"nr": 1}]
    assert llm.prompts == ["p", "p\n\nRespond ONLY with valid JSON."]
    stubborn = ScriptedLlm(lambda prompt, system: "still prose", tmp_path / "other")
    with pytest.raises(LlmError, match="did not return JSON"):
        stubborn.ask_json("p", system="s", model="m", environment={})
    assert len(stubborn.seen) == 2
