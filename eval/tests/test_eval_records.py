"""A recorded result is never written again - whatever command runs, however often."""

from __future__ import annotations

import json

import pytest
from cgeval import __main__ as cli
from cgeval import records
from cgeval.records import RecordExists, claim, write, write_json
from tiny import by_hand, open_tiny, world


def test_claims_never_name_a_file_that_exists(records):
    assert claim("scale").name == "scale.json"
    write_json(records / "scale.json", {"run": 1})
    assert claim("scale").name == "scale-control.json"
    write_json(records / "scale-control.json", {"run": 2})
    assert claim("scale").name == "scale-control-2.json"
    write_json(records / "scale-control-2.json", {"run": 3})
    assert claim("scale").name == "scale-control-3.json"


def test_a_pipeline_run_after_the_recorded_one_is_a_control(records):
    write_json(records / "dev-pipeline.json", {})
    assert claim("dev-pipeline", then="dev-control").name == "dev-control.json"
    write_json(records / "dev-control.json", {})
    assert claim("dev-pipeline", then="dev-control").name == "dev-control-2.json"


def test_a_measurement_of_a_kept_graph_is_numbered_beside_its_run(records):
    stem = "acceptance-control-remeasured"
    assert claim(stem, then=stem).name == "acceptance-control-remeasured.json"
    write_json(records / f"{stem}.json", {})
    assert claim(stem, then=stem).name == "acceptance-control-remeasured-2.json"


def test_a_label_names_exactly_one_file_and_is_refused_if_taken(records):
    assert claim("dev-pipeline", label="final").name == "dev-pipeline-final.json"
    write_json(records / "dev-pipeline-final.json", {})
    with pytest.raises(RecordExists, match=r"dev-pipeline-final\.json is a recorded result"):
        claim("dev-pipeline", label="final")


def test_writing_fails_rather_than_replace_what_appeared_since_the_claim(records):
    path = claim("scale")
    write_json(path, {"first": True})
    with pytest.raises(RecordExists):
        write_json(path, {"second": True})
    with pytest.raises(RecordExists):
        write(path, "anything")
    assert json.loads(path.read_text(encoding="utf-8")) == {"first": True}


def test_records_and_kept_graphs_move_together(tmp_path, monkeypatch):
    # The kept graph of a run is found by the name of its record: one switch moves both.
    monkeypatch.setenv("CGEVAL_DIR", str(tmp_path / "elsewhere"))
    assert records.results_dir() == tmp_path / "elsewhere" / "results"
    assert records.work_dir() == tmp_path / "elsewhere" / ".work"
    monkeypatch.delenv("CGEVAL_DIR")
    assert records.results_dir() == records.EVAL / "results"


def test_provenance_names_command_time_and_code():
    said = records.provenance("python -m cgeval truth dev")
    assert said["command"] == "python -m cgeval truth dev"
    assert said["at"][:2] == "20" and "T" in said["at"]
    assert said["code"] and " " not in said["code"]


# --- the commands ------------------------------------------------------------------------


@pytest.fixture
def tiny_world(monkeypatch, tmp_path):
    """The command line with the tiny world as its only formulated world."""
    worlds = tmp_path / "worlds"
    worlds.mkdir()
    world().save(worlds / "dev.json")
    monkeypatch.setattr(cli, "worlds_dir", lambda: worlds)
    return worlds


def _stored(records) -> list[str]:
    return sorted(path.name for path in records.iterdir())


def test_truth_keeps_the_recorded_result_and_stores_a_control_beside_it(records, tiny_world, home, capsys):
    assert cli.main(["truth", "dev"]) == 0
    first = (records / "dev-truth.json").read_bytes()
    assert cli.main(["truth", "dev"]) == 0
    assert cli.main(["truth", "dev"]) == 0
    assert _stored(records) == ["dev-truth-control-2.json", "dev-truth-control.json", "dev-truth.json"]
    assert (records / "dev-truth.json").read_bytes() == first
    assert "dev-truth.json is a recorded result and is kept; this run is stored as dev-truth-control.json" in capsys.readouterr().out


def test_a_result_says_how_it_came_about(records, tiny_world, home):
    cli.main(["truth", "dev", "--label", "check"])
    run = json.loads((records / "dev-truth-check.json").read_text(encoding="utf-8"))["run"]
    assert run["command"] == "python -m cgeval truth dev --label check"
    assert set(run) == {"command", "at", "code"}


def test_a_taken_label_is_refused_before_anything_is_measured(records, tiny_world, home, monkeypatch, capsys):
    cli.main(["truth", "dev", "--label", "final"])
    monkeypatch.setattr(cli, "run_truth", lambda *a, **k: pytest.fail("measured although the label is taken"))
    assert cli.main(["truth", "dev", "--label", "final"]) == 2
    assert "dev-truth-final.json is a recorded result and is kept" in capsys.readouterr().err


def test_no_save_stores_nothing(records, tiny_world, home, capsys):
    assert cli.main(["truth", "dev", "--no-save"]) == 0
    assert _stored(records) == []
    assert "not stored (--no-save)" in capsys.readouterr().out


def test_a_formulated_world_is_never_formulated_again(records, tiny_world, monkeypatch, capsys):
    before = (tiny_world / "dev.json").read_bytes()
    monkeypatch.setattr(cli, "formulate", lambda *a, **k: pytest.fail("formulated a world that exists"))
    assert cli.main(["world", "dev"]) == 2
    assert "is formulated" in capsys.readouterr().err
    assert (tiny_world / "dev.json").read_bytes() == before


@pytest.mark.parametrize("command", ["world", "truth", "pipeline", "documents"])
def test_a_world_is_always_named(command, capsys):
    # Without a name these commands once ran on every world - the acceptance world among them.
    with pytest.raises(SystemExit):
        cli.main([command])
    assert "the following arguments are required: name" in capsys.readouterr().err


def test_measure_wants_a_recorded_run(records, capsys):
    with pytest.raises(SystemExit) as stopped:
        cli.main(["measure", "dev-pipeline"])
    assert "no recorded result dev-pipeline.json" in str(stopped.value)


# --- kept graphs -------------------------------------------------------------------------


def _keep(folder):
    (folder / "home").mkdir(parents=True)


def test_a_run_keeps_its_graph_under_its_own_name(records):
    _keep(records.parent / ".work" / "dev-pipeline-final")
    assert cli.kept_run("dev-pipeline-final").name == "dev-pipeline-final"


def test_the_folder_of_a_world_belongs_to_its_last_run_only(records):
    # Before runs kept their graph under their own name, each pipeline run replaced the graph of the
    # one before. What lies in the world's folder is the control run's graph - not the recorded run's.
    _keep(records.parent / ".work" / "acceptance")
    write_json(records / "acceptance-pipeline.json", {})
    assert cli.kept_run("acceptance-pipeline").name == "acceptance"
    write_json(records / "acceptance-control.json", {})
    assert cli.kept_run("acceptance-control").name == "acceptance"
    with pytest.raises(SystemExit, match="no kept graph for 'acceptance-pipeline'"):
        cli.kept_run("acceptance-pipeline")


def test_measuring_a_kept_graph_again_is_stored_beside_its_run(records, tiny_world, home, tmp_path):
    kept = tmp_path / "kept"
    run = open_tiny(kept / "home")
    by_hand(run)
    write_json(kept / "produced.json", {str(truth_id): ids for truth_id, ids in run.produced.items()})
    run.close()
    recorded = {"world": "dev", "build_seconds": 12.5, "llm": {"calls": 7}, "false_alarms": 0.5}
    write_json(records / "dev-control.json", recorded)
    before = (records / "dev-control.json").read_bytes()

    assert cli.main(["measure", "dev-control", "--graph", str(kept)]) == 0
    assert (records / "dev-control.json").read_bytes() == before
    again = json.loads((records / "dev-control-remeasured.json").read_text(encoding="utf-8"))
    assert again["false_alarms_strict"] == pytest.approx(8 / 12)
    assert again["build_seconds"] == 12.5 and again["llm"] == {"calls": 7}  # carried over from the run
    assert again["remeasured"] == {"run": "dev-control.json", "graph": str(kept)}
    cli.main(["measure", "dev-control", "--graph", str(kept)])
    assert (records / "dev-control-remeasured-2.json").is_file()
