"""The scale test: where conflicts come from, what must hold after a run, what can be parked, what is timed."""

from __future__ import annotations

import os

import pytest
from cgeval import __main__ as cli
from cgeval import checks, scale
from cgeval.records import RecordExists

from contextgraph import templates
from contextgraph.embedding import HashEmbedder
from contextgraph.graph import Graph
from contextgraph.writer import Proposal


@pytest.fixture
def graph(home):
    templates.create_graph(scale.GRAPH, "software")
    opened = Graph.open(scale.GRAPH, embedder=HashEmbedder())
    yield opened
    opened.close()


def say(graph: Graph, component: str, aspect: str, value: str, **more):
    proposal = Proposal(aspect=aspect, value=value, text=f"{component}: {aspect} is {value}.", node=(component,), type="component", kind="rule", activity="code", **more)
    written = graph.writer.write(proposal, source="agent", author="agent", focus=graph.default_focus())
    assert written.statement is not None, written.reason
    return written.statement


# --- where conflicts come from -------------------------------------------------------------


def test_the_origin_of_a_conflict_is_read_from_the_pairs_the_checker_judged(graph, monkeypatch):
    store = graph.store
    # Two values on a single-valued slot: the slot check opens the conflict when the second is written.
    say(graph, "Importer", "Indentation", "tabs")
    say(graph, "Importer", "Indentation", "2 spaces")
    # Two values side by side on a multi-valued slot: only the checker can call them incompatible.
    first, second = say(graph, "Importer", "Linter", "ruff"), say(graph, "Importer", "Linter", "never ruff")
    store.record_pair(first.id, second.id, "incompatible")
    graph.writer.contest("contradiction", [first.id, second.id], "two values without an explicit change")
    # Across two nodes the checker says so in the note.
    here, there = say(graph, "Importer", "Runtime", "Python 3.13"), say(graph, "Billing API", "Runtime", "Go 1.23")
    store.open_conflict("contradiction", [here.id, there.id], "found by the checker across two nodes")
    # A pair the checker looked at and let stand, joined later by a third value: the slot check's conflict.
    one, two = say(graph, "Importer", "Formatter", "black"), say(graph, "Importer", "Formatter", "black, line length 100")
    store.record_pair(one.id, two.id, "specialization")
    say(graph, "Importer", "Formatter", "yapf")

    monkeypatch.setattr(store, "journal", lambda **_: pytest.fail("the journal forgets; the origin must not lean on it"))
    result = scale.conflict_breakdown(graph)
    assert result["conflicts_by_origin"] == {"checker, one node": 1, "checker, two nodes": 1, "slot check, one node": 2}
    assert result["largest_conflict"] == 3
    assert result["statements_in_conflicts"] == 9
    assert result["conflicts_on_the_project_node"] == 0


# --- what must hold after a run ------------------------------------------------------------


def test_a_graph_the_write_path_built_holds_its_promises(graph):
    say(graph, "Importer", "Indentation", "tabs")
    say(graph, "Importer", "Indentation", "2 spaces")  # an open conflict, two active members
    say(graph, "Importer", "Formatter", "black")
    say(graph, "Importer", "Formatter", "yapf", revision=True)  # a replacement on its own slot
    found = checks.invariants(graph.store)
    assert {name: check["count"] for name, check in found.items()} == {
        "open_conflicts_with_fewer_than_two_active": 0,
        "replacements_across_slots": 0,
    }
    assert checks.violated(found) == []


def test_an_open_conflict_with_one_active_member_is_a_violation(graph):
    store = graph.store
    old, new = say(graph, "Importer", "Indentation", "tabs"), say(graph, "Importer", "Indentation", "2 spaces")
    conflict = store.list_conflicts()[0]
    store.set_status(old.id, "superseded", replaced_by=new.id)  # behind the write path's back: nothing closes the conflict
    found = checks.invariants(store)
    assert found["open_conflicts_with_fewer_than_two_active"] == {"count": 1, "examples": [f"C{conflict.id}"]}
    assert checks.violated(found) == ["open_conflicts_with_fewer_than_two_active"]


def test_a_statement_merged_into_another_aspect_is_a_violation(graph):
    store = graph.store
    typing, library = say(graph, "Price Engine", "Typing", "strict"), say(graph, "Price Engine", "Preferred Library", "pydantic")
    functions, files = say(graph, "Price Engine", "Naming (Functions)", "snake_case"), say(graph, "Price Engine", "Naming (Files)", "snake_case")
    elsewhere = say(graph, "Tax Engine", "Typing", "strict")
    store.set_status(typing.id, "merged", replaced_by=library.id)
    store.set_status(functions.id, "merged", replaced_by=files.id)
    store.set_status(elsewhere.id, "superseded", replaced_by=library.id)
    found = checks.invariants(store)["replacements_across_slots"]
    assert found["count"] == 3
    assert found["by_status"] == {"merged": 2, "superseded": 1}
    assert found["by_what_differs"] == {"aspect": 1, "node": 1, "view": 1}
    assert found["examples"][0] == f"#{typing.id} [price-engine | Typing] merged -> #{library.id} [price-engine | Preferred Library]"


# --- parked nodes --------------------------------------------------------------------------


def test_the_software_template_cannot_park_a_node_so_no_share_is_reported(graph):
    say(graph, "Importer", "Indentation", "tabs")
    result = scale.parked(graph, graph.store.nodes(scaffold=False))
    assert result == {"unassigned_possible_for": [], "unassigned_share": None, "unassigned_among_those_types": None}


def test_with_the_parent_rule_of_the_scale_test_a_task_without_its_feature_is_parked(home):
    templates.create_graph(scale.GRAPH, "software")
    assert scale.add_parent_rules(scale.GRAPH) == {"task": ["feature", "bug"]}
    graph = Graph.open(scale.GRAPH, embedder=HashEmbedder())  # the changed ontology is valid: it loads
    try:
        def work(node: tuple[str, ...], type_: str):
            return graph.writer.write(
                Proposal(aspect="Priority", value="high", text=f"{node[-1]} is urgent.", node=node, type=type_), source="agent", focus=graph.default_focus()
            )

        work(("Bulk upload",), "feature")
        assert work(("Bulk upload", "Map the columns"), "task").node.unassigned is False
        assert work(("Rotate the keys",), "task").node.unassigned is True
        say(graph, "Importer", "Indentation", "tabs")
        result = scale.parked(graph, graph.store.nodes(scaffold=False))
        assert result["unassigned_possible_for"] == ["task"]
        assert result["unassigned_share"] == pytest.approx(1 / 4)
        assert (result["unassigned_among_those_types"]["count"], result["unassigned_among_those_types"]["of"]) == (1, 2)
    finally:
        graph.close()


# --- what is timed -------------------------------------------------------------------------


def test_the_prompts_are_the_same_for_the_same_nodes(graph):
    for name in ("Importer", "Billing API", "Web Client"):
        say(graph, name, "Indentation", "tabs")
    nodes = graph.store.nodes(scaffold=False)
    first, second = scale.prompts(nodes, 8), scale.prompts(nodes, 8)
    assert first == second and len({text for text, _ in first}) == 8
    assert [text.startswith("What is the") for text, _ in first] == [False, True] * 4
    assert [focus is not None for _, focus in first] == [True, False, False, False] * 2


def test_latency_says_what_it_measures(graph):
    say(graph, "Importer", "Indentation", "tabs")
    result = scale.latency(graph, graph.store.nodes(scaffold=False), count=6)
    assert result["read_prompts"] == 6
    assert "Reader.read alone" in result["read_measures"] and "without formatting, HTTP and the hook process" in result["read_measures"]
    assert 0 < result["read_ms_p50"] <= result["read_ms_p95"] <= result["read_ms_max"]
    assert result["read_formatted_ms_p50"] >= result["read_ms_p50"]


def test_a_hook_timing_that_fails_does_not_cost_the_run(monkeypatch, tmp_path):
    def broken(home, graph, prompts):
        raise RuntimeError("the service did not start")

    monkeypatch.setattr(scale.live, "hook_latency", broken)
    assert scale.timed_hook(tmp_path, ["a prompt"]) == {"error": "RuntimeError: the service did not start"}


def test_a_run_whose_agents_wrote_nothing_still_ends_with_a_result(home, monkeypatch):
    # No round for the agents, so no model is asked: the service, its HTTP door, the filler through
    # the write path and everything that is looked at afterwards run as in a real run.
    monkeypatch.setenv("CG_PORT", os.environ["CG_PORT"])  # the run points it at its own server
    result = scale.run(home, agent_statements=0, total=12, hook=False)
    assert result["parent_rules_added"] == {"task": ["feature", "bug"]}
    assert result["agent_statements_produced"] == 0 and result["agent_nodes"] == 0
    assert result["statements_total"] == 12 and result["filler_statements"] == 12
    assert result["read_prompts"] == scale.READ_PROMPTS  # asked about the filler's components instead
    assert result["unassigned_possible_for"] == ["task"] and result["unassigned_share"] is None
    assert result["conflicts_by_origin"] == {} and checks.violated(result["checks"]) == []
    assert result["llm"]["calls"] == 0 and "hook" not in result


# --- a kept graph, measured again ----------------------------------------------------------


def test_a_kept_graph_is_measured_again_without_a_model(home):
    templates.create_graph(scale.GRAPH, "software")
    graph = Graph.open(scale.GRAPH, embedder=HashEmbedder())
    say(graph, "Importer", "Indentation", "tabs")
    say(graph, "Importer", "Indentation", "2 spaces")
    after_agents = graph.store.counts()
    say(graph, "Filler One", "Indentation", "tabs")  # what came after the agents
    graph.close()
    recorded = {"after_agents": after_agents, "agent_outcomes": {"stored": 1, "conflict": 1, "refused": 2}, "agent_seconds": 71, "llm": {"calls": 3}}
    result = scale.remeasure(home, recorded)
    assert result["agent_nodes"] == 1  # the Importer; the filler's node is not the agents'
    assert result["statements_total"] == 3
    assert result["conflicts_per_1000_agent_statements"] == pytest.approx(1000 * 1 / 2)
    assert result["conflicts_by_origin"] == {"slot check, one node": 1}
    assert result["agent_seconds"] == 71 and result["llm"] == {"calls": 3}  # carried over from the run
    assert checks.violated(result["checks"]) == []
    assert "hook" not in result


# --- the command ---------------------------------------------------------------------------


def _canned(violations: int = 0) -> dict:
    return {
        "statements_total": 3, "counts": {"nodes": 2}, "read_ms_p50": 1.0, "read_ms_p95": 2.0, "read_ms_max": 3.0,
        "read_formatted_ms_p50": 1.1, "read_formatted_ms_p95": 2.1, "unassigned_possible_for": [],
        "conflicts_per_1000_agent_statements": 0.0, "conflicts_by_origin": {}, "conflicts_on_the_project_node": 0,
        "statements_in_conflicts": 0, "largest_conflict": 0,
        "checks": {"replacements_across_slots": {"count": violations, "examples": ["#1 -> #2"] * violations}},
        "placement_sample": [{"node": "Importer", "type": "component", "path": "meridian › Components › Importer", "unassigned": False, "statements": ["[Indentation] tabs | here"]}],
        "conflict_sample": [{"kind": "contradiction", "note": "", "statements": ["a", "b"]}],
    }  # fmt: skip


def test_the_scale_command_never_writes_over_a_recorded_run(records, monkeypatch, capsys):
    monkeypatch.setattr(scale, "run", lambda home, **options: _canned())
    assert cli.main(["scale", "--no-hook"]) == 0
    first = {path.name: path.read_bytes() for path in records.iterdir()}
    assert sorted(first) == ["scale-conflicts.md", "scale-placements.md", "scale.json"]
    assert cli.main(["scale", "--no-hook"]) == 0
    assert sorted(path.name for path in records.iterdir()) == [
        "scale-conflicts.md", "scale-control-conflicts.md", "scale-control-placements.md", "scale-control.json",
        "scale-placements.md", "scale.json",
    ]  # fmt: skip
    assert all((records / name).read_bytes() == content for name, content in first.items())
    assert "| 1 | Importer | component | meridian › Components › Importer | [Indentation] tabs / here |  |" in (records / "scale-placements.md").read_text(encoding="utf-8")
    assert "unassigned: not measurable" in capsys.readouterr().out


def test_the_scale_command_fails_when_a_check_is_violated_and_still_keeps_the_result(records, monkeypatch, capsys):
    monkeypatch.setattr(scale, "run", lambda home, **options: _canned(violations=2))
    assert cli.main(["scale", "--no-hook"]) == 1
    assert (records / "scale.json").is_file()
    assert "VIOLATED replacements across slots: 2" in capsys.readouterr().out


def test_samples_are_never_written_twice(records):
    record = records / "scale.json"
    scale.write_samples(_canned(), record)
    with pytest.raises(RecordExists):
        scale.write_samples(_canned(), record)
