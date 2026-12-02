"""The service: sessions, commands, capture and extraction, tools, HTTP rules. A scripted model only."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import urllib.error
import urllib.request

import pytest

from contextgraph import client, paths
from contextgraph.config import ConfigError, Problem
from contextgraph.embedding import EmbeddingUnavailable, HashEmbedder
from contextgraph.errors import Invalid, NotFound
from contextgraph.llm import LlmError
from contextgraph.service import commands
from contextgraph.service.core import NOT_BOUND, Service
from contextgraph.service.http import Api, make_server
from contextgraph.store import StoreError
from helpers import ScriptedLlm, edit, write_graph

STATEMENT = {
    "node": "",
    "aspect": "Indentation",
    "value": "4 spaces",
    "kind": "rule",
    "modality": "valid",
    "activity": "code",
    "revision": False,
    "text": "Code is indented with 4 spaces.",
}


class Script:
    """Answers of the scripted model; replace ``answer`` per test."""

    def __init__(self):
        self.answer = "[]"

    def __call__(self, prompt, system):
        return self.answer(prompt, system) if callable(self.answer) else self.answer


@pytest.fixture
def script():
    return Script()


@pytest.fixture
def service(cg_home, tmp_path, script):
    write_graph()
    made = Service(embedder=HashEmbedder(), llm=ScriptedLlm(script, tmp_path), background=False)
    yield made
    made.close()


@pytest.fixture
def api(service):
    return Api(service, shutdown=lambda: None)


def bound(service, session_id="s1", graph="northstar"):
    session = service.session(session_id)
    commands.run(service, session, graph)
    return session


def run(service, session, line):
    return commands.run(service, session, line)


def failing_with(error):
    def fail(*args, **kwargs):
        raise error

    return fail


# --- binding ---------------------------------------------------------------------------


def test_listing_graphs_offers_a_choice_that_the_next_prompt_can_take(service, api):
    write_graph("demo")
    session = service.session("s1")
    text = run(service, session, "")
    assert "  1. demo\n  2. northstar\n" in text and "templates: minimal, software, team" in text
    answer = api.prompt({"session": "s1", "text": " 2 "})
    assert answer["command"] and 'bound to the context graph "northstar"' in answer["context"]
    assert session.graph == "northstar" and session.choices == []

    run(service, session, "")
    assert api.prompt({"session": "s1", "text": "demo"})["command"] and session.graph == "demo"
    assert "  1. demo  (bound to this session)" in run(service, session, "")
    assert "command" not in api.prompt({"session": "s1", "text": "something else entirely"})  # offer withdrawn
    assert "command" not in api.prompt({"session": "s1", "text": "2"})
    run(service, session, "")
    created = api.prompt({"session": "s1", "text": "new fresh --template minimal"})
    assert 'Created the context graph "fresh" from template "minimal"' in created["context"] and session.graph == "fresh"


def test_an_unfinished_quote_in_the_answer_to_an_offer_is_taken_literally(service, api):
    run(service, service.session("s1"), "")
    answer = api.prompt({"session": "s1", "text": 'new "abc'})
    assert answer["command"] and "invalid graph name '\"abc'" in answer["context"]


def test_no_graphs_yet(cg_home, tmp_path, script):
    empty = Service(embedder=HashEmbedder(), llm=ScriptedLlm(script, tmp_path), background=False)
    assert run(empty, empty.session("s1"), "").startswith("There are no context graphs on this machine yet.")
    empty.close()


def test_bind_by_name_persists_for_hook_and_status_line(service):
    session = service.session("s1")
    text = run(service, session, "northstar")
    assert text.splitlines()[0] == 'This session is now bound to the context graph "northstar".'
    assert 'statements that name no node go to "Northstar Platform"' in text
    assert "Content: 5 nodes, 0 active statements, 0 documents, 0 open conflicts, 0 unassigned nodes." in text
    stored = client.read_session("s1")
    assert stored["graph"] == "northstar" and stored["focus"] is None
    assert run(service, service.session("s2"), "nope") == (
        'There is no graph "nope" (existing: northstar). Create it with /context-graph new nope.'
    )
    assert "not a valid graph name" in run(service, session, "bad/name")
    assert client.read_session("s2") is None and client.read_session("never-seen") is None


def test_binding_survives_a_service_restart(service, cg_home, tmp_path, script):
    session = bound(service)
    run(service, session, "focus team")
    service.close()
    again = Service(embedder=HashEmbedder(), llm=ScriptedLlm(script, tmp_path), background=False)
    restored = again.session("s1")
    assert (restored.graph, restored.focus, restored.focus_label) == ("northstar", "team", "Team")
    again.close()


def test_new_graph_from_template(service):
    session = service.session("s1")
    text = run(service, session, "new shop --template team")
    assert 'Created the context graph "shop" from template "team"' in text and session.graph == "shop"
    assert (paths.graph_dir("shop") / "guide.md").is_file()
    assert run(service, session, "new shop") == 'Graph "shop" already exists. Bind it with /context-graph shop.'
    assert "cannot be a graph name" in run(service, session, "new focus")
    assert "unknown template 'nope'" in run(service, session, "new other --template nope")
    assert run(service, session, "new") == "Usage: /context-graph new <name> [--template <t>]"


def test_focus_commands(service):
    session = bound(service)
    assert run(service, session, "focus") == "No focus set."
    assert run(service, session, "focus NSP") == "Focus: Northstar Platform"
    assert run(service, session, "focus team") == "Focus: Northstar Platform › Team"
    assert client.read_session("s1")["focus_label"] == "Team"
    assert "No node 'nowhere'" in run(service, session, "focus nowhere")
    assert session.focus == "team"
    assert run(service, session, "focus off") == "Focus cleared." and session.focus is None
    assert run(service, service.session("unbound"), "focus team") == NOT_BOUND


def test_unbind_and_help(service):
    session = bound(service)
    assert run(service, session, "unbind") == 'This session is no longer bound to "northstar".'
    assert not session.bound and client.read_session("s1") is None
    assert "/context-graph ontology test" in run(service, session, "help")


# --- session start ---------------------------------------------------------------------


def test_session_start_binds_through_the_repository_file(service, api, tmp_path):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / ".contextgraph.yaml").write_text("version: 1\ngraph: northstar\nfocus: team\n", encoding="utf-8")
    answer = api.session_start({"session": "s1", "cwd": str(repo / "src"), "source": "startup", "author": "fatih"})
    assert answer["bound"]
    assert answer["context"].startswith('ContextGraph: this session uses the context graph "northstar" (focus: Northstar Platform › Team).')
    assert "cg_remember" in answer["context"] and "never call cg_resolve or cg_forget" in answer["context"]
    session = service.session("s1")
    assert (session.focus, session.author, session.repo_file) == ("team", "fatih", str(repo / ".contextgraph.yaml"))


def test_session_start_says_who_stores_what(service, api, cg_home):
    bound(service)
    started = api.session_start({"session": "s1", "cwd": "", "source": "resume"})["context"]
    assert "What the user types is captured automatically - never store it again." in started
    # Without capture the agent is the one who has to store what the user states.
    edit(cg_home / "graphs" / "northstar" / "settings.yaml", "capture: true", "capture: false")
    run(service, service.session("s1"), "reload")
    started = api.session_start({"session": "s1", "cwd": "", "source": "resume"})["context"]
    assert "Nothing is captured automatically in this graph: use cg_remember" in started
    assert "never store it again" not in started


def test_session_start_without_repository_file_or_binding_says_nothing(api, tmp_path):
    assert api.session_start({"session": "s1", "cwd": str(tmp_path), "source": "startup"}) == {"context": "", "bound": False}


def test_session_start_reports_problems(service, api, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".contextgraph.yaml").write_text("version: 1\ngraph: elsewhere\n", encoding="utf-8")
    answer = api.session_start({"session": "s1", "cwd": str(repo), "source": "startup"})
    assert not answer["bound"] and 'names the graph "elsewhere", which does not exist' in answer["context"]
    (repo / ".contextgraph.yaml").write_text("version: 1\ngraf: northstar\n", encoding="utf-8")
    answer = api.session_start({"session": "s2", "cwd": str(repo), "source": "startup"})
    assert ".contextgraph.yaml is invalid and was ignored" in answer["context"] and "graf: unknown field" in answer["context"]


def test_a_graph_this_version_cannot_open_is_said_out_loud(service, api, cg_home, tmp_path, script):
    bound(service)
    service.close()
    db = sqlite3.connect(paths.data_dir("northstar") / "graph.db")
    db.execute("PRAGMA user_version=99")
    db.close()
    later = Service(embedder=HashEmbedder(), llm=ScriptedLlm(script, tmp_path), background=False)
    try:
        refused = "graph.db was written by a newer ContextGraph (file version 99, this version reads up to"
        started = Api(later, shutdown=lambda: None).session_start({"session": "s1", "cwd": "", "source": "resume"})
        assert started["context"].startswith('ContextGraph: The graph "northstar" this session is bound to cannot be opened:\n')
        assert refused in started["context"]
        text = run(later, later.session("s2"), "northstar")
        assert text.startswith('Graph "northstar" cannot be opened: ') and refused in text and not later.session("s2").bound
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / ".contextgraph.yaml").write_text("version: 1\ngraph: northstar\n", encoding="utf-8")
        started = Api(later, shutdown=lambda: None).session_start({"session": "s1", "cwd": str(repo), "source": "startup"})
        assert started["context"].count(refused) == 1 and "Could not bind to graph" in started["context"]
    finally:
        later.close()


def test_compaction_resets_what_the_session_has_seen(service, api):
    session = bound(service)
    service.graph("northstar").writer.write(
        __import__("contextgraph.writer", fromlist=["Proposal"]).Proposal(
            aspect="Indentation", value="2 spaces", text="Indent with 2 spaces.", kind="rule", activity="code"
        ),
        source="human",
        focus="northstar",
    )
    first = api.prompt({"session": "s1", "text": "Implement the parser."})
    second = api.prompt({"session": "s1", "text": "Implement the parser."})
    assert first["statements"] == 1 and second["statements"] == 0 and second["context"] == ""
    api.session_start({"session": "s1", "cwd": "", "source": "resume"})
    assert api.prompt({"session": "s1", "text": "Implement the parser."})["statements"] == 0
    api.session_start({"session": "s1", "cwd": "", "source": "compact"})
    assert api.prompt({"session": "s1", "text": "Implement the parser."})["statements"] == 1
    assert session.bound


# --- prompts: injection and capture ------------------------------------------------------


def test_unbound_session_gets_nothing_and_costs_nothing(service, api):
    assert api.prompt({"session": "nobody", "text": "Implement the parser for the importer."}) == {}
    assert service.status()["queue"] == 0 and service.open_graphs() == []


def test_prompt_is_captured_extracted_and_written(service, api, script):
    session = bound(service)
    session.author = "fatih"
    script.answer = json.dumps([STATEMENT])
    answer = api.prompt({"session": "s1", "text": "We indent code with 4 spaces here."})
    assert answer["context"] == "" and service.status()["queue"] == 1
    assert service.drain(check=False)
    graph = service.graph("northstar")
    statement = graph.store.statements_for(["northstar"])[0]
    assert (statement.source, statement.author, statement.session, statement.kind) == ("extraction", "fatih", "s1", "rule")
    assert service.counters["written_stored"] == 1 and service.counters["extractions"] == 1
    assert "UTTERANCE (by fatih):\nWe indent code with 4 spaces here." in service.llm.prompts[0]
    # The next work order in any session of this graph gets the rule.
    other = bound(service, "s2")
    assert "Code is indented with 4 spaces." in api.prompt({"session": other.id, "text": "Implement the CSV parser."})["context"]


def test_a_failing_read_neither_breaks_the_prompt_nor_loses_the_capture(service, api, monkeypatch):
    bound(service)

    def broken(*args, **kwargs):
        raise RuntimeError("index on fire")

    monkeypatch.setattr("contextgraph.reader.Reader.read", broken)
    answer = api.prompt({"session": "s1", "text": "We always indent with 4 spaces."})
    assert answer == {"context": "", "statements": 0, "milliseconds": 0.0}
    assert service.status()["queue"] == 1 and service.last_error == "reading: RuntimeError: index on fire"


def test_what_is_not_captured(service, api, cg_home):
    bound(service)
    for text in ("short", "/context-graph status", "   /compact now please   "):
        api.prompt({"session": "s1", "text": text})
    assert service.status()["queue"] == 0
    edit(cg_home / "graphs" / "northstar" / "settings.yaml", "capture: true", "capture: false")
    run(service, service.session("s1"), "reload")
    api.prompt({"session": "s1", "text": "We always indent with 4 spaces."})
    assert service.status()["queue"] == 0


def test_extraction_failure_is_noted_not_raised(service, api, script):
    bound(service)
    script.answer = "this is not json"
    api.prompt({"session": "s1", "text": "We always indent with 4 spaces."})
    assert service.drain(check=False)
    assert service.last_error.startswith("extraction: LlmError: model did not return JSON")
    assert service.counters["errors_extraction"] == 1


def test_extraction_uses_the_provider_of_the_calling_session(service, api, script, cg_home):
    paths.config_file().write_text(
        "version: 1\nmodels:\n  vertex: {extract: claude-haiku-5-5@vertex, check: claude-haiku-5-5@vertex}\n", encoding="utf-8"
    )
    bound(service)
    vertex = {"CLAUDE_CODE_USE_VERTEX": "1", "ANTHROPIC_VERTEX_PROJECT_ID": "proj", "CLOUD_ML_REGION": "eu", "HOME": "/evil"}
    api.prompt({"session": "s1", "text": "We always indent with 4 spaces.", "routing": vertex})
    api.prompt({"session": "s2", "text": "irrelevant"})
    bound(service, "s2")
    api.prompt({"session": "s2", "text": "We always indent with 2 spaces.", "routing": {}})
    service.drain(check=False)
    (first_command, _, first_env), (second_command, _, second_env) = service.llm.seen
    assert first_command[first_command.index("--model") + 1] == "claude-haiku-5-5@vertex"
    assert (first_env["CLAUDE_CODE_USE_VERTEX"], first_env["ANTHROPIC_VERTEX_PROJECT_ID"]) == ("1", "proj")
    assert first_env["CG_INTERNAL"] == "1" and first_env.get("HOME") != "/evil"
    assert second_command[second_command.index("--model") + 1] == "claude-haiku-5-5"
    assert "CLAUDE_CODE_USE_VERTEX" not in second_env
    assert "vertex" not in run(service, service.session("s2"), "status").split("Provider:")[1].splitlines()[0]
    assert "Provider: auto -> vertex" in run(service, service.session("s1"), "status")


# --- tools -------------------------------------------------------------------------------


def test_remember_with_structure_needs_no_model(service, api):
    bound(service)
    arguments = {"statement": "Never use lodash.", "aspect": "Forbidden Library", "value": "lodash", "kind": "rule"}
    answer = api.tool_remember({"session": "s1", "arguments": arguments})
    assert answer["text"].startswith("#1 [Forbidden Library] on 'Northstar Platform': stored")
    assert answer["results"][0]["outcome"] == "stored" and service.llm.seen == []
    statement = service.graph("northstar").store.get_statement(1)
    assert (statement.source, statement.author, statement.text) == ("agent", "agent", "Never use lodash.")
    assert "already known as #1, merged" in api.tool_remember({"session": "s1", "arguments": arguments})["text"]
    refused = api.tool_remember({"session": "s1", "arguments": {"statement": "x", "aspect": "Budget", "value": "1"}})
    assert refused["text"] == "not written: aspect 'Budget' is protected: only humans may write it"


def test_remember_free_text_is_structured_by_the_model(service, api, script):
    bound(service)
    script.answer = json.dumps([STATEMENT])
    answer = api.tool_remember({"session": "s1", "arguments": {"statement": "We indent with 4 spaces."}})
    assert "[Indentation] on 'Northstar Platform': stored" in answer["text"]
    assert "UTTERANCE (by agent):" in service.llm.prompts[0]
    script.answer = "[]"
    nothing = api.tool_remember({"session": "s1", "arguments": {"statement": "Hello there, how are you?"}})
    assert nothing["text"].startswith("Nothing stored")
    with pytest.raises(Invalid, match="needs a statement"):
        api.tool_remember({"session": "s1", "arguments": {"statement": "  "}})


def test_search_neighborhood_and_status_tools(service, api):
    bound(service)
    remember = lambda **a: api.tool_remember({"session": "s1", "arguments": a})  # noqa: E731
    remember(statement="Anna owns the order import epic.", node=["I2 Logistics", "S2.1A Order import"], type="epic", aspect="Owner", value="Anna")
    remember(statement="Never use lodash.", aspect="Forbidden Library", value="lodash", kind="rule")
    found = api.tool_search({"session": "s1", "arguments": {"query": "who owns S2.1A", "limit": 5}})["text"]
    assert "[fact · Owner] Anna owns the order import epic." in found
    assert api.tool_search({"session": "s1", "arguments": {"query": "who owns S2.1A"}})["text"] == found  # no deduplication
    assert api.tool_search({"session": "s1", "arguments": {"query": "zebra crossing"}})["text"] == "No matching entries found."
    around = api.tool_neighborhood({"session": "s1", "arguments": {"node": "S2.1A", "depth": 9}})["text"]
    assert around.startswith("NEIGHBORHOOD of Northstar Platform › Initiatives › S2.1A Order import [epic] - ")
    assert "- S2.1A Order import -OWNED_BY-> Anna (#1)" in around and "Statements on S2.1A Order import:" in around
    assert "depth 3" in around  # the depth is capped
    with pytest.raises(NotFound, match="No node 'nope'"):
        api.tool_neighborhood({"session": "s1", "arguments": {"node": "nope"}})
    assert "Graph: northstar" in api.tool_status({"session": "s1"})["text"]
    with pytest.raises(NotFound, match="not bound"):
        api.tool_search({"session": "unbound", "arguments": {"query": "x"}})


def test_tools_fall_back_to_the_session_of_the_working_directory(service, api):
    session = service.session("s1", cwd="/work/project")
    commands.run(service, session, "northstar")
    assert api.tool_conflicts({"session": "", "cwd": "/work/project"})["text"] == "No open conflicts."
    with pytest.raises(NotFound, match="not bound"):
        api.tool_conflicts({"session": "", "cwd": "/somewhere/else"})


def test_conflicts_resolve_and_forget(service, api):
    bound(service)
    for value in ("2 spaces", "tabs"):
        api.tool_remember({"session": "s1", "arguments": {"statement": f"Indent with {value}.", "aspect": "Indentation", "value": value}})
    listing = api.tool_conflicts({"session": "s1"})["text"]
    assert listing.startswith("1 open conflict(s).") and "C1 (contradiction)" in listing
    assert "⚠ open conflict C1" in api.prompt({"session": "s1", "text": "How do we indent code?"})["context"]
    with pytest.raises(Invalid, match="'winner' must be a number"):
        api.tool_resolve({"session": "s1", "arguments": {"conflict": "C1", "winner": "the second"}})
    resolved = api.tool_resolve({"session": "s1", "arguments": {"conflict": "C1", "winner": "#2"}})["text"]
    assert resolved == "Conflict C1 resolved: #2 holds; #1 no longer active."
    assert api.tool_forget({"session": "s1", "arguments": {"statement": 2}})["text"].startswith("Statement #2 is now rejected")
    assert run(service, service.session("s1"), "conflicts") == "No open conflicts."


def test_document_tools(service, api):
    bound(service)
    text = "# Runbook\n\n## Rollback\n\nRestore the snapshot, then restart the workers.\n"
    written = api.tool_write_document({"session": "s1", "arguments": {"key": "docs/runbook.md", "text": text, "node": "team"}})
    assert written["text"] == "Stored document 'docs/runbook.md' (Runbook): version 1, 1 section(s), assigned to Northstar Platform › Team."
    again = api.tool_write_document({"session": "s1", "arguments": {"key": "docs/runbook.md", "text": text}})
    assert "unchanged (version 1)" in again["text"]
    read = api.tool_read_document({"session": "s1", "arguments": {"key": "runbook", "section": "rollback"}})["text"]
    assert read.endswith("## Rollback\nRestore the snapshot, then restart the workers.")
    assert "DOCUMENTS" in api.tool_search({"session": "s1", "arguments": {"query": "how to restore the snapshot and restart workers"}})["text"]


# --- files -------------------------------------------------------------------------------


def test_reload_reports_changes_and_keeps_the_last_valid_state_on_errors(service, cg_home):
    session = bound(service)
    folder = cg_home / "graphs" / "northstar"
    edit(folder / "scaffold.yaml", "name: Team,       ", "name: People,")
    text = run(service, session, "reload")
    assert text.splitlines()[:2] == ["Files loaded and valid.", "Scaffold nodes updated: team"]
    edit(folder / "ontology.yaml", "anchor: [team]", "anchor: [nowhere]")
    text = run(service, session, "reload")
    assert text.startswith("The files are invalid. Nothing was changed; the last valid state stays active:")
    assert "ontology.yaml:34: types.person.anchor[0]: unknown scaffold id 'nowhere'" in text
    assert "File problems (last valid state active):" in run(service, session, "status")
    assert "problem(s). /context-graph reload would change nothing" in run(service, session, "validate")
    edit(folder / "ontology.yaml", "anchor: [nowhere]", "anchor: [team]")
    assert run(service, session, "validate").startswith("The files are valid.")


def test_validate_and_reload_say_which_aspects_were_left_behind(service, api, cg_home):
    session = bound(service)
    api.tool_remember({"session": "s1", "arguments": {"statement": "Indent with 2 spaces.", "aspect": "Indentation", "value": "2 spaces"}})
    edit(cg_home / "graphs" / "northstar" / "ontology.yaml", "  Indentation:\n", "  Indent Style:\n")
    warning = "Warning: aspect 'Indentation' is no longer declared in ontology.yaml, but 1 active statement(s) were written for it"
    assert warning in run(service, session, "validate") and warning in run(service, session, "reload")


def test_validate_shows_drift_and_move_fixes_unassigned(service, api):
    session = bound(service)
    api.tool_remember({"session": "s1", "arguments": {"statement": "S9.1 is open.", "node": "S9.1 Loyalty", "type": "epic", "aspect": "Status", "value": "open"}})
    api.tool_remember({"session": "s1", "arguments": {"statement": "I9 is open.", "node": "I9 Retention", "type": "initiative", "aspect": "Status", "value": "open"}})
    listing = run(service, session, "unassigned")
    assert "1 unassigned node(s)" in listing and "s9-1 (S9.1 Loyalty, epic) - now below initiatives, belongs below a initiative" in listing
    assert run(service, session, "move S9.1 team") == "Moved 'S9.1 Loyalty' below 'Team'. It stays marked unassigned: a epic belongs below a initiative."
    assert run(service, session, "move S9.1 I9") == "Moved 'S9.1 Loyalty' below 'I9 Retention'."
    assert run(service, session, "unassigned") == "No unassigned nodes."
    assert "Every node sits where the current rules would place it." in run(service, session, "validate")
    assert "is a scaffold node" in run(service, session, "move team decisions")
    assert run(service, session, "move S9.1") .startswith("Usage: /context-graph move")
    assert "No node 'ghost'" in run(service, session, "move ghost team")
    assert run(service, session, "move I9 S9.1") == "Cannot move: moving 'i9' below 's9-1' would create a cycle"


def test_a_defect_while_moving_is_not_reported_as_a_refusal(service, api, monkeypatch):
    session = bound(service)
    api.tool_remember({"session": "s1", "arguments": {"statement": "I9 is open.", "node": "I9 Retention", "type": "initiative", "aspect": "Status", "value": "open"}})
    monkeypatch.setattr(service.graph("northstar").store, "move_node", failing_with(KeyError("row")))
    with pytest.raises(KeyError):
        run(service, session, "move I9 team")


def test_a_move_happens_whole_or_not_at_all(service, api, monkeypatch):
    """Re-hanging, marking and noting it are three writes: half of them would leave a node that sits
    under the right parent and still counts as unassigned."""
    session = bound(service)
    api.tool_remember({"session": "s1", "arguments": {"statement": "S9.1 is open.", "node": "S9.1 Loyalty", "type": "epic", "aspect": "Status", "value": "open"}})
    api.tool_remember({"session": "s1", "arguments": {"statement": "I9 is open.", "node": "I9 Retention", "type": "initiative", "aspect": "Status", "value": "open"}})
    store = service.graph("northstar").store
    monkeypatch.setattr(store, "mark_unassigned", failing_with(StoreError("the mark could not be written")))
    assert run(service, session, "move S9.1 I9") == "Cannot move: the mark could not be written"
    assert store.get_node("s9-1").parent == "initiatives" and store.journal(kind="node_moved") == []


def test_ontology_command_and_tool(service, api):
    session = bound(service)
    api.tool_remember({"session": "s1", "arguments": {"statement": "We cache in Redis.", "aspect": "Cache Layer", "value": "Redis"}})
    text = run(service, session, "ontology")
    assert "- epic (anchor initiatives; below initiative; ids S\\d+(\\.\\d+)*[A-Z]?): Larger work package" in text
    assert "- Status [views: Jira, Plan]: single, status; for initiative, epic, story. Lifecycle state." in text
    assert "- Budget: single, number; protected (humans only)." in text
    assert "- Owner: single, -> person via OWNED_BY. Responsible person." in text
    assert "Free aspects in use (not in ontology.yaml; candidates to add):\n- Cache Layer (1x), e.g. Redis" in text
    assert "Guide:" not in text
    (paths.graph_dir("northstar") / "guide.md").write_text("Name stories after tickets.", encoding="utf-8")
    run(service, session, "reload")
    assert api.tool_ontology({"session": "s1"})["text"].endswith("Guide:\nName stories after tickets.")
    # Following the hint takes the aspect off the list: it is declared now, whatever its statements were written as.
    edit(paths.graph_dir("northstar") / "ontology.yaml", "  Forbidden Library:", "  Cache Layer:\n    description: Cache technology.\n    cardinality: single\n  Forbidden Library:")
    run(service, session, "reload")
    text = run(service, session, "ontology")
    assert "- Cache Layer: single, text. Cache technology." in text and "Free aspects in use" not in text


def test_ontology_test_runs_examples_through_the_extraction(service, script):
    session = bound(service)
    script.answer = json.dumps([{"node": "S2.1A Order import", "type": "story", "aspect": "Status", "value": "started", "text": "The epic order import started."}])
    assert run(service, session, "ontology test") == "1 of 1 examples gave the expected type."  # the id pattern decides: epic
    assert service.graph("northstar").store.counts()["statements_active"] == 0  # nothing was written
    assert "Last ontology test" in run(service, session, "ontology")
    script.answer = json.dumps([{"node": "Order import", "type": "story", "aspect": "Status", "value": "started", "text": "x"}])
    service.llm = ScriptedLlm(script, paths.home() / "other-cache")
    failed = run(service, session, "ontology test")
    assert failed.startswith("0 of 1 examples gave the expected type.")
    assert 'expected epic, got story: "We\'re starting the epic order import (S2.1A)."' in failed


def test_changed_examples_trigger_the_ontology_test(service, script, cg_home):
    session = bound(service)
    script.answer = json.dumps([{"node": "Dana", "type": "person", "aspect": "Role", "value": "lead", "text": "Dana leads."}])
    edit(
        cg_home / "graphs" / "northstar" / "ontology.yaml",
        "    description: A human working on the project.\n",
        "    description: A human working on the project.\n    examples: [\"Dana leads the team.\"]\n",
    )
    assert "the ontology test is running" in run(service, session, "reload")
    assert service.ontology_tests["northstar"]["total"] == 2
    assert "the ontology test" not in run(service, session, "reload")  # nothing changed this time


def test_status_text(service):
    session = bound(service)
    text = run(service, session, "status")
    assert "Graph: northstar" in text and "Focus: (none; default northstar)" in text
    assert "Provider: auto -> subscription; models: extract claude-haiku-5-5, check claude-haiku-5-5" in text
    assert "Behaviour: capture on, free aspects allow_marked, focus mode soft, max 10 statements above relevance 0.35" in text
    assert "Embedding model: hash-384 (ready)" in text
    assert "This session is not bound to a graph." in run(service, service.session("x"), "status")


# --- loader ------------------------------------------------------------------------------


def test_jsonl_loader(service, api, tmp_path):
    records = [
        {"type": "statement", "node": ["I2", "S2.1A"], "aspect": "Status (Jira)", "value": "In Progress", "text": "S2.1A is in progress.", "author": "jira", "time": "2026-11-30T10:00:00Z"},
        {"type": "node", "name": "S2.1A Order import", "node_type": "epic", "parent": "I2", "aliases": ["Order import"]},
        {"type": "node", "name": "I2 Logistics", "node_type": "initiative"},
        {"type": "document", "key": "docs/epic.md", "text": "# Epic\n\nAbout the order import.", "node": "S2.1A"},
        {"type": "statement", "node": "S2.1A", "aspect": "Status (Jira)", "value": "in progress", "text": "dup"},
        {"type": "statement", "node": "S2.1A", "aspect": "Status", "value": "x", "text": "x", "source": "robot"},
        {"type": "mystery"},
    ]
    file = tmp_path / "data.jsonl"
    file.write_text("\n".join(json.dumps(r) for r in records) + "\nnot json\n", encoding="utf-8")
    tally = api.load({"graph": "northstar", "path": str(file)})
    assert (tally["nodes"], tally["documents"], tally["statements"], tally["merged"]) == (2, 1, 2, 1)
    assert len(tally["errors"]) == 3 and "unknown source 'robot'" in tally["errors"][2]
    graph = service.graph("northstar")
    epic = graph.store.get_node("s2-1a")
    assert epic.parent == "i2" and set(epic.aliases) == {"Order import", "S2.1A"}
    statement = graph.store.statements_for(["s2-1a"])[0]
    assert (statement.source, statement.author) == ("human", "jira") and statement.created_at == pytest.approx(1796032800.0)
    with pytest.raises(NotFound, match="no JSONL file"):
        api.load({"graph": "northstar", "path": str(tmp_path / "missing.jsonl")})
    (tmp_path / "binary.jsonl").write_bytes(b"\xff\xfe\x00")
    with pytest.raises(Invalid, match=r"cannot read .*binary\.jsonl"):
        api.load({"graph": "northstar", "path": str(tmp_path / "binary.jsonl")})


# --- HTTP --------------------------------------------------------------------------------


@pytest.fixture
def server(service, monkeypatch):
    server = make_server(service, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("CG_PORT", str(server.server_address[1]))
    yield server
    server.shutdown()
    server.server_close()


def raw(server, path="/status", *, headers=None, body=b"{}", method="POST"):
    request = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}{path}", data=body, method=method)
    for name, value in (headers if headers is not None else {"Content-Type": "application/json"}).items():
        request.add_header(name, value)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_http_round_trip_through_the_client(server, service):
    status = client.post("/status")
    assert status["version"] and status["graphs"] == ["northstar"] and status["home"] == str(paths.home())
    assert "bound to the context graph" in client.post("/command", {"session": "s1", "arguments": "northstar"})["text"]
    assert client.post("/prompt", {"session": "s1", "text": "hello"})["context"] == ""
    assert client.service_status()["sessions_bound"] == 1


def test_http_refuses_browsers_and_other_content(server):
    assert raw(server, headers={"Content-Type": "application/json", "Origin": "http://evil.example"}) == (403, {"error": "requests from browsers are refused"})
    assert raw(server, headers={"Content-Type": "text/plain"})[0] == 403
    assert raw(server, headers={})[0] == 403
    assert raw(server, headers={"Content-Type": "application/json", "Host": "evil.example"}) == (403, {"error": "this service only answers on 127.0.0.1"})
    assert raw(server, method="GET", body=None)[0] == 405
    assert raw(server, "/nope")[0] == 404
    assert raw(server, body=b"[1, 2]")[0] == 400 and raw(server, body=b"{broken")[0] == 400


def test_http_maps_errors_to_status_codes(server):
    with pytest.raises(client.ServiceError, match="not bound") as caught:
        client.post("/tool/search", {"session": "nobody", "arguments": {"query": "x"}})
    assert caught.value.status == 404
    client.post("/command", {"session": "s1", "arguments": "northstar"})
    with pytest.raises(client.ServiceError, match="needs a statement") as caught:
        client.post("/tool/remember", {"session": "s1", "arguments": {}})
    assert caught.value.status == 400


@pytest.mark.parametrize(
    ("error", "status", "message"),
    [
        (NotFound("unknown statement #7"), 404, "unknown statement #7"),
        (Invalid("conflict C1 is already resolved"), 400, "conflict C1 is already resolved"),
        (StoreError("the root cannot be moved"), 400, "the root cannot be moved"),
        (ConfigError([Problem("ontology.yaml", 3, "types", "must not be empty")]), 400, "ontology.yaml:3: types: must not be empty"),
        (LlmError("no answer within 180 s"), 502, "The language model could not be reached: no answer within 180 s"),
    ],
    ids=lambda value: type(value).__name__ if isinstance(value, Exception) else None,
)
def test_http_answers_what_the_code_refuses_by_its_kind(server, service, monkeypatch, caplog, error, status, message):
    monkeypatch.setattr(service, "status", failing_with(error))
    with caplog.at_level(logging.DEBUG, logger="contextgraph.http"):
        assert raw(server) == (status, {"error": message})
    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]


@pytest.mark.parametrize("defect", [KeyError("x"), ValueError("invalid literal"), IndexError("list index out of range")], ids=lambda e: type(e).__name__)
def test_http_answers_a_defect_with_500_and_logs_its_traceback(server, service, monkeypatch, caplog, defect):
    """A stray KeyError below a handler is a bug. It must never pass for "not found" or "bad request"."""
    monkeypatch.setattr(service, "status", failing_with(defect))
    with caplog.at_level(logging.ERROR, logger="contextgraph.http"):
        assert raw(server) == (500, {"error": f"{type(defect).__name__}: {defect}"})
    [record] = caplog.records
    assert record.getMessage() == "request /status failed" and record.exc_info[1] is defect


def test_http_refuses_arguments_that_are_no_numbers(server):
    client.post("/command", {"session": "s1", "arguments": "northstar"})
    for path, arguments in (("/tool/search", {"query": "x", "limit": "many"}), ("/tool/neighborhood", {"node": "team", "depth": "deep"})):
        with pytest.raises(client.ServiceError, match="must be a number") as caught:
            client.post(path, {"session": "s1", "arguments": arguments})
        assert caught.value.status == 400
    with pytest.raises(client.ServiceError, match="'timeout' must be a number of seconds") as caught:
        client.post("/drain", {"timeout": "soon"})
    assert caught.value.status == 400


def test_shutdown_request_stops_the_server(service):
    stopped = threading.Event()
    api = Api(service, shutdown=stopped.set)
    assert api.shutdown({}) == {"stopping": True} and stopped.wait(2)


def test_client_reports_an_unreachable_service(monkeypatch):
    monkeypatch.setenv("CG_PORT", "1")
    assert client.service_status(timeout=0.3) is None
    with pytest.raises(client.ServiceError, match="not reachable"):
        client.post("/status", timeout=0.3)


# --- background ---------------------------------------------------------------------------


def test_background_threads_write_and_check(cg_home, tmp_path, script, monkeypatch):
    write_graph()
    monkeypatch.setattr("contextgraph.service.core.CHECK_INTERVAL_SECONDS", 0.05)
    script.answer = json.dumps([STATEMENT])
    live = Service(embedder=HashEmbedder(), llm=ScriptedLlm(script, tmp_path), background=True, idle_hours=0)
    try:
        session = bound(live)
        live.prompt(session, "We indent code with 4 spaces here.")
        assert live.drain(timeout=10)
        graph = live.graph("northstar")
        assert graph.store.counts()["statements_active"] == 1
        deadline = time.time() + 5
        while graph.store.pending_checks(1) and time.time() < deadline:
            time.sleep(0.05)
        assert graph.store.pending_checks(1) == []
    finally:
        live.close()


class SlowModel(HashEmbedder):
    """An embedding model whose first load takes as long as the test wants - like the download of a first start."""

    def __init__(self) -> None:
        super().__init__()
        self.arrived = threading.Event()
        self.loaded = False

    def load(self) -> None:
        if not self.arrived.wait(10):
            raise EmbeddingUnavailable("the download did not finish")
        self.loaded = True

    def embed(self, texts):
        if not self.loaded:
            raise EmbeddingUnavailable("the model is still loading")
        return super().embed(texts)


def test_nothing_waits_for_the_embedding_model_of_a_first_start(cg_home, tmp_path, script, monkeypatch):
    write_graph()
    monkeypatch.setattr("contextgraph.service.core.CHECK_INTERVAL_SECONDS", 0.05)
    model = SlowModel()
    live = Service(embedder=model, llm=ScriptedLlm(script, tmp_path), background=True, idle_hours=0)
    try:
        session = bound(live)
        graph = live.graph("northstar")
        probe = HashEmbedder().embed_one("indent")
        assert live.embedder_state == "loading"
        # Writing and reading work at once, by full text; nothing blocks on the download.
        written = live.remember(session, graph, "We indent code with 4 spaces.", {"aspect": "Indentation", "value": "4 spaces"})
        statement = written[0].statement
        assert "We indent code with 4 spaces." in live.search(session, graph, "How do we indent code?")
        assert graph.store.similarities(probe, [statement.id]) == {}
        assert "(loading)" in live.status(session)["embedder"]

        model.arrived.set()
        deadline = time.time() + 5
        while time.time() < deadline and not graph.store.similarities(probe, [statement.id]):
            time.sleep(0.05)
        assert live.embedder_state == "ready"
        assert statement.id in graph.store.similarities(probe, [statement.id])
    finally:
        model.arrived.set()
        live.close()


def test_an_unavailable_model_is_retried_later_not_on_every_request(cg_home, tmp_path, script, monkeypatch):
    monkeypatch.setattr("contextgraph.service.core.CHECK_INTERVAL_SECONDS", 0.05)
    attempts = []

    class Offline(HashEmbedder):
        def load(self) -> None:
            attempts.append(time.time())
            raise EmbeddingUnavailable("no network")

    live = Service(embedder=Offline(), llm=ScriptedLlm(script, tmp_path), background=True, idle_hours=0)
    try:
        time.sleep(0.4)  # several check rounds
        assert len(attempts) == 1 and live.embedder_state == "unavailable: no network"
        monkeypatch.setattr("contextgraph.service.core.EMBEDDER_RETRY_SECONDS", 0.0)
        live._next_warm_up = 0.0
        deadline = time.time() + 3
        while len(attempts) < 2 and time.time() < deadline:
            time.sleep(0.05)
        assert len(attempts) >= 2
    finally:
        live.close()


def test_idle_service_asks_to_be_stopped(cg_home, tmp_path, script, monkeypatch):
    monkeypatch.setattr("contextgraph.service.core.CHECK_INTERVAL_SECONDS", 0.05)
    stopped = threading.Event()
    idle = Service(embedder=HashEmbedder(), llm=ScriptedLlm(script, tmp_path), background=True, idle_hours=1e-9, on_idle=stopped.set)
    try:
        assert stopped.wait(3)
    finally:
        idle.close()
