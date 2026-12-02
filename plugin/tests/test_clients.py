"""The thin clients: hook, MCP server, status line and command line - run the way Claude Code runs them."""

from __future__ import annotations

import ast
import io
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from contextgraph import client, mcp_stdio, paths
from contextgraph.embedding import HashEmbedder
from contextgraph.service.core import Service
from contextgraph.service.http import make_server
from helpers import ScriptedLlm, write_graph

PLUGIN = Path(__file__).resolve().parent.parent
BIN = PLUGIN / "bin"
#: The oldest interpreter the clients must run under: macOS ships Python 3.9 as /usr/bin/python3.
SYSTEM_PYTHON = "/usr/bin/python3" if Path("/usr/bin/python3").exists() else sys.executable
CLIENT_FILES = [
    PLUGIN / "src/contextgraph/__init__.py",
    PLUGIN / "src/contextgraph/errors.py",
    PLUGIN / "src/contextgraph/constants.py",
    PLUGIN / "src/contextgraph/paths.py",
    PLUGIN / "src/contextgraph/client.py",
    PLUGIN / "src/contextgraph/mcp_stdio.py",
    BIN / "cg-hook.py",
    BIN / "cg-mcp.py",
    BIN / "cg-statusline.py",
    BIN / "cg",
]


@pytest.fixture
def live(cg_home, tmp_path, monkeypatch):
    """A real service behind a real HTTP server on a free local port."""
    write_graph()
    service = Service(embedder=HashEmbedder(), llm=ScriptedLlm(lambda p, s: "[]", tmp_path), background=False)
    server = make_server(service, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("CG_PORT", str(server.server_address[1]))
    yield service
    server.shutdown()
    server.server_close()
    service.close()


def run_script(script, *arguments, stdin="", env=None):
    environment = {**os.environ, **(env or {})}
    environment.pop("CG_DEBUG", None)
    done = subprocess.run(
        [SYSTEM_PYTHON, str(BIN / script), *arguments],
        input=stdin,
        capture_output=True,
        text=True,
        env=environment,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0 or script == "cg", done.stderr
    return done


def hook(event, payload, **env):
    out = run_script("cg-hook.py", event, stdin=json.dumps(payload), env=env).stdout
    return json.loads(out)["hookSpecificOutput"] if out else None


# --- compatibility ---------------------------------------------------------------------


@pytest.mark.parametrize("file", CLIENT_FILES, ids=lambda f: f.name)
def test_clients_are_python_39_syntax(file):
    ast.parse(file.read_text(encoding="utf-8"), feature_version=(3, 9))


def test_clients_import_nothing_heavy():
    code = (
        f"import sys; sys.path.insert(0, {str(PLUGIN / 'src')!r}); import contextgraph.client, contextgraph.mcp_stdio; "
        "bad = [m for m in ('numpy', 'yaml', 'jsonschema', 'fastembed', 'sqlite3') if m in sys.modules]; "
        "print(bad)"
    )
    done = subprocess.run([SYSTEM_PYTHON, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


# --- hook ------------------------------------------------------------------------------


def test_hook_is_silent_inside_the_plugins_own_model_calls(live):
    payload = {"session_id": "s1", "cwd": "/tmp", "prompt": "/context-graph northstar"}
    assert hook("prompt", payload, CG_INTERNAL="1") is None
    assert not live.session("s1").bound


def test_hook_stays_out_of_unbound_sessions_and_never_starts_the_service(cg_home, monkeypatch):
    monkeypatch.setenv("CG_PORT", "1")  # nothing listens here; any attempt to reach the service would fail
    assert hook("prompt", {"session_id": "s1", "cwd": "/tmp", "prompt": "Implement the parser."}) is None
    assert hook("session-start", {"session_id": "s1", "cwd": "/tmp", "source": "startup"}) is None
    assert not paths.run_dir().exists()


def test_hook_survives_garbage(cg_home):
    for stdin in ("", "not json", "[1, 2]", '{"prompt": 5}'):
        assert run_script("cg-hook.py", "prompt", stdin=stdin).stdout == ""
    assert run_script("cg-hook.py", "unknown-event", stdin="{}").stdout == ""


def test_hook_runs_commands_and_injects_context(live):
    bound = hook("prompt", {"session_id": "s1", "cwd": "/tmp", "prompt": "/context-graph northstar"})
    assert bound["hookEventName"] == "UserPromptSubmit"
    assert bound["additionalContext"].startswith("CONTEXT GRAPH COMMAND RESULT (already executed; relay it to the user):\nThis session is now bound")
    session = live.session("s1")
    assert session.graph == "northstar" and session.author
    namespaced = hook("prompt", {"session_id": "s1", "cwd": "/tmp", "prompt": "/context-graph:context-graph focus team"})
    assert namespaced["additionalContext"].endswith("Focus: Northstar Platform › Team")
    live.remember(session, live.graph("northstar"), "Indent with 2 spaces.", {"aspect": "Indentation", "value": "2 spaces", "kind": "rule", "activity": "code"})
    injected = hook("prompt", {"session_id": "s1", "cwd": "/tmp", "prompt": "Implement the CSV parser."})
    assert 'CONTEXT GRAPH "northstar"' in injected["additionalContext"] and "Indent with 2 spaces." in injected["additionalContext"]
    assert hook("prompt", {"session_id": "s1", "cwd": "/tmp", "prompt": "Implement the CSV parser."}) is None  # nothing new
    assert hook("prompt", {"session_id": "s1", "cwd": "/tmp", "prompt": "/help"}) is None  # other commands are not ours


def test_hook_forwards_the_answer_to_an_offered_choice(live):
    listing = hook("prompt", {"session_id": "s9", "cwd": "/tmp", "prompt": "/context-graph"})
    assert "1. northstar" in listing["additionalContext"] and paths.pending_file("s9").is_file()
    chosen = hook("prompt", {"session_id": "s9", "cwd": "/tmp", "prompt": "1"})
    assert "bound to the context graph" in chosen["additionalContext"]
    assert not paths.pending_file("s9").exists() and live.session("s9").graph == "northstar"


def test_hook_reports_the_sessions_routing_but_no_secrets(live):
    hook(
        "prompt",
        {"session_id": "s1", "cwd": "/tmp", "prompt": "/context-graph northstar"},
        CLAUDE_CODE_USE_VERTEX="1",
        ANTHROPIC_VERTEX_PROJECT_ID="proj",
        ANTHROPIC_API_KEY="do-not-forward",
    )
    assert live.session("s1").routing == {"CLAUDE_CODE_USE_VERTEX": "1", "ANTHROPIC_VERTEX_PROJECT_ID": "proj"}
    assert "do-not-forward" not in paths.session_file("s1").read_text()


def test_session_start_hook_binds_through_the_repository_file(live, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".contextgraph.yaml").write_text("version: 1\ngraph: northstar\nfocus: team\n", encoding="utf-8")
    started = hook("session-start", {"session_id": "s5", "cwd": str(repo), "source": "startup"})
    assert started["hookEventName"] == "SessionStart"
    assert 'this session uses the context graph "northstar" (focus: Northstar Platform › Team)' in started["additionalContext"]
    assert hook("session-start", {"session_id": "other", "cwd": str(tmp_path), "source": "startup"}) is None


# --- status line -------------------------------------------------------------------------


def test_status_line_shows_graph_and_focus(live):
    line = lambda sid: run_script("cg-statusline.py", stdin=json.dumps({"session_id": sid})).stdout  # noqa: E731
    assert line("s1") == ""
    hook("prompt", {"session_id": "s1", "cwd": "/tmp", "prompt": "/context-graph northstar"})
    assert line("s1") == "cg: northstar"
    hook("prompt", {"session_id": "s1", "cwd": "/tmp", "prompt": "/context-graph focus team"})
    assert line("s1") == "cg: northstar › Team"
    assert run_script("cg-statusline.py", stdin="garbage").stdout == ""


# --- MCP ---------------------------------------------------------------------------------


def rpc(method, params=None, request_id=1):
    return {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}}


def test_mcp_handshake_and_tool_list():
    answer = mcp_stdio.handle(rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}))
    result = answer["result"]
    assert result["protocolVersion"] == "2025-06-18" and result["capabilities"] == {"tools": {"listChanged": False}}
    assert result["serverInfo"]["name"] == "contextgraph" and "cg_search" in result["instructions"]
    newer = mcp_stdio.handle(rpc("initialize", {"protocolVersion": "2099-01-01"}))
    assert newer["result"]["protocolVersion"] == mcp_stdio.SUPPORTED_PROTOCOLS[0]
    assert mcp_stdio.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert mcp_stdio.handle(rpc("ping"))["result"] == {}
    tools = mcp_stdio.handle(rpc("tools/list"))["result"]["tools"]
    assert [t["name"] for t in tools] == [
        "cg_search", "cg_neighborhood", "cg_remember", "cg_conflicts", "cg_resolve",
        "cg_forget", "cg_ontology", "cg_read_document", "cg_write_document", "cg_status",
    ]  # fmt: skip
    for tool in tools:
        schema = tool["inputSchema"]
        assert schema["type"] == "object" and set(schema["required"]) <= set(schema["properties"])
        assert len(tool["description"]) > 40
    assert mcp_stdio.handle(rpc("resources/list"))["error"]["code"] == -32601
    assert mcp_stdio.handle("nonsense")["error"]["code"] == -32600


def test_mcp_tool_calls_reach_the_service(live, monkeypatch):
    hook("prompt", {"session_id": "s1", "cwd": "/tmp", "prompt": "/context-graph northstar"})
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "s1")
    call = lambda name, **arguments: mcp_stdio.handle(rpc("tools/call", {"name": name, "arguments": arguments}))["result"]  # noqa: E731
    stored = call("cg_remember", statement="Never use lodash.", aspect="Forbidden Library", value="lodash", kind="rule")
    assert stored["isError"] is False and "stored" in stored["content"][0]["text"]
    assert "Never use lodash." in call("cg_search", query="forbidden lodash library")["content"][0]["text"]
    assert call("cg_conflicts")["content"][0]["text"] == "No open conflicts."
    assert "Graph: northstar" in call("cg_status")["content"][0]["text"]
    failed = call("cg_neighborhood", node="nowhere")
    assert failed["isError"] is True and "No node 'nowhere'" in failed["content"][0]["text"]
    assert call("cg_unknown")["isError"] is True
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "someone-else")
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", "/some/other/project")
    unbound = call("cg_search", query="x")
    assert unbound["isError"] is True and "not bound" in unbound["content"][0]["text"]


def test_mcp_stale_session_id_falls_back_to_the_working_directory(live, monkeypatch, tmp_path):
    hook("prompt", {"session_id": "new-id", "cwd": str(tmp_path), "prompt": "/context-graph northstar"})
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "id-before-clear")
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    answer = mcp_stdio.handle(rpc("tools/call", {"name": "cg_conflicts", "arguments": {}}))["result"]
    assert answer["isError"] is False


def test_mcp_stdio_loop_and_subprocess(live):
    lines = [
        json.dumps(rpc("initialize", {"protocolVersion": "2025-06-18"}, 1)),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        "this is not json",
        "",
        json.dumps([rpc("ping", request_id=2), rpc("tools/list", request_id=3)]),
    ]
    out = io.StringIO()
    mcp_stdio.serve(io.StringIO("\n".join(lines) + "\n"), out)
    answers = [json.loads(line) for line in out.getvalue().splitlines()]
    assert answers[0]["id"] == 1 and answers[1]["error"]["code"] == -32700
    assert [a["id"] for a in answers[2]] == [2, 3]

    done = run_script("cg-mcp.py", stdin="\n".join([*lines[:2], json.dumps(rpc("tools/list", request_id=7))]) + "\n")
    replies = [json.loads(line) for line in done.stdout.splitlines()]
    assert [r["id"] for r in replies] == [1, 7] and len(replies[1]["result"]["tools"]) == 10


# --- command line ------------------------------------------------------------------------


def cg(*arguments):
    done = run_script("cg", *arguments)
    return done.returncode, done.stdout.strip(), done.stderr.strip()


def test_cli_without_a_running_service(cg_home, monkeypatch):
    monkeypatch.setenv("CG_PORT", "1")
    write_graph()
    assert cg("status") == (0, f"The ContextGraph service is not running (it starts on demand). Home: {paths.home()}", "")
    assert cg("graphs") == (0, "northstar", "")
    assert cg("help")[1].startswith("cg - the ContextGraph command line.")
    assert cg("nope", "status")[0] == 1 and "There is no graph 'nope'" in cg("nope", "status")[2]
    assert cg("stop") == (0, "The service was not running.", "")
    assert cg("log")[1].startswith("No log yet")
    assert "statusLine" in cg("statusline")[1]


def test_cli_against_a_running_service(live, tmp_path):
    assert "Graphs: northstar" in cg("status")[1]
    assert "Graph: northstar" in cg("northstar", "status")[1]
    code, out, _ = cg("northstar", "remember", "We indent with 4 spaces.", "--aspect", "Indentation", "--value", "4 spaces", "--kind", "rule")
    assert code == 0 and "[Indentation] on 'Northstar Platform': stored" in out
    statement = live.graph("northstar").store.get_statement(1)
    assert statement.source == "human" and statement.author  # the command line writes as a human
    assert "We indent with 4 spaces." in cg("northstar", "search", "how", "do", "we", "indent")[1]
    assert cg("northstar", "conflicts")[1] == "No open conflicts."
    assert cg("northstar", "validate")[1].startswith("The files are valid.")
    assert "Created the context graph" in cg("new", "extra", "--template", "minimal")[1]
    assert not paths.session_file("cli:new").exists() and not paths.session_file("cli:northstar").exists()
    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps({"type": "node", "name": "Anna", "node_type": "person"}) + "\n", encoding="utf-8")
    assert cg("northstar", "load", str(data))[1].startswith("1 nodes, 0 documents, 0 statements")
    document = tmp_path / "guide.md"
    document.write_text("# Guide\n\nRestore the snapshot first.\n", encoding="utf-8")
    assert "Stored document 'docs/guide.md'" in cg("northstar", "doc", "write", "docs/guide.md", str(document), "--node", "team")[1]
    assert cg("northstar", "doc", "read", "guide")[1].endswith("Restore the snapshot first.")
    assert cg("northstar", "forget", "1")[1].startswith("Statement #1 is now rejected")
    assert cg("northstar", "frobnicate")[0] == 1


def test_ensure_service_replaces_a_service_of_another_plugin_version(monkeypatch):
    calls = []
    statuses = iter([{"version": "0.0.1", "root": "/old"}, None, None, {"version": client.__version__, "root": str(client.plugin_root())}])
    alive = iter([True, False])  # the old process needs a moment to go
    monkeypatch.setattr(client, "service_status", lambda timeout=1.0: next(statuses))
    monkeypatch.setattr(client, "post", lambda path, payload=None, timeout=8.0: calls.append(path) or {})
    monkeypatch.setattr(client, "start_service", lambda: calls.append("start"))
    monkeypatch.setattr(client, "service_alive", lambda: next(alive, False))
    monkeypatch.setattr(client.time, "sleep", lambda seconds: None)
    status = client.ensure_service(wait=5.0)
    assert calls == ["/shutdown", "start"] and status["version"] == client.__version__


def test_ensure_service_waits_for_a_busy_service_instead_of_starting_a_twin(monkeypatch):
    calls = []
    current = {"version": client.__version__, "root": str(client.plugin_root())}
    statuses = iter([None, None, current])
    monkeypatch.setattr(client, "service_status", lambda timeout=1.0: next(statuses))
    monkeypatch.setattr(client, "start_service", lambda: calls.append("start"))
    monkeypatch.setattr(client, "service_alive", lambda: True)
    monkeypatch.setattr(client.time, "sleep", lambda seconds: None)
    assert client.ensure_service(wait=5.0) == current and calls == []


def test_service_alive_reads_the_pid_file(cg_home):
    assert not client.service_alive()
    paths.run_dir().mkdir(parents=True)
    paths.pid_file().write_text(str(os.getpid()), encoding="utf-8")
    assert client.service_alive()
    paths.pid_file().write_text("not a pid", encoding="utf-8")
    assert not client.service_alive()


def test_service_command_and_environment(monkeypatch, cg_home):
    monkeypatch.setattr(client, "find_uv", lambda: "/opt/uv")
    command = client.service_command()
    assert command[:4] == ["/opt/uv", "run", "--project", str(PLUGIN)] and command[-3:] == ["python", "-m", "contextgraph.service"]
    assert "--frozen" in command and "--no-dev" in command
    monkeypatch.setenv("CG_INTERNAL", "1")
    environment = client.service_environment()
    assert "CG_INTERNAL" not in environment and environment["UV_PROJECT_ENVIRONMENT"] == str(cg_home / "venv")
    monkeypatch.setattr(client, "find_uv", lambda: None)
    with pytest.raises(client.ServiceError, match="needs 'uv'"):
        client.service_command()
