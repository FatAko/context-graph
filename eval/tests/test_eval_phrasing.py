"""Natural phrasings: measured through the read path, the held-out half sealed and counted."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from cgeval import __main__ as cli
from cgeval import heldout, phrasing
from cgeval.heldout import Sealed, count_evaluation, evaluations, seal, unseal
from cgeval.records import write_json
from cgeval.stats import wilson

from contextgraph.embedding import HashEmbedder

SECRET = "zebra crossing protocol"

PROMPTS = [
    {"text": "Add retry handling to the importer", "kind": "work", "activity": "code", "language": "en", "split": "dev"},
    {"text": "Schreib bitte Tests für den Parser", "kind": "work", "activity": "test", "language": "de", "split": "dev"},
    {"text": "how do I cut a release here?", "kind": "howto", "activity": "operations", "language": "en", "split": "dev"},
    {"text": "who owns the importer?", "kind": "fact", "activity": "", "language": "en", "split": "dev"},
    {"text": "ok thanks", "kind": "chat", "activity": "", "language": "en", "split": "dev"},
    {"text": "tell me a joke", "kind": "offtopic", "activity": "", "language": "en", "split": "dev"},
    {"text": f"Implement the {SECRET}", "kind": "work", "activity": "code", "language": "en", "split": "test"},
    {"text": f"lol, {SECRET}", "kind": "chat", "activity": "", "language": "en", "split": "test"},
]


@pytest.fixture
def prompt_file(tmp_path):
    path = tmp_path / "phrasing.json"
    phrasing.save(PROMPTS, path)
    return path


class Scripted:
    """A bench whose reader hands out the statements a test names, per prompt."""

    def __init__(self, arrives: dict[str, set[int]]):
        self.rules = {"code": {1, 2}, "test": {3, 4}, "operations": {7, 8}}
        self.every_rule = {1, 2, 3, 4, 7, 8}
        self.reader = self
        self.arrives = arrives

    def read(self, text: str):
        ids = self.arrives.get(text, set())
        return SimpleNamespace(statements=[SimpleNamespace(statement=SimpleNamespace(id=statement_id)) for statement_id in sorted(ids)])


# --- sealing -------------------------------------------------------------------------------


def test_a_sealed_item_shows_nothing_of_itself():
    sealed = Sealed({"text": SECRET})
    assert SECRET not in repr(sealed) and SECRET not in str(sealed) and SECRET not in f"{sealed} {[sealed]!r}"
    assert not hasattr(sealed, "__dict__")
    with pytest.raises(TypeError):
        json.dumps({"prompt": sealed})
    assert sealed.open() == {"text": SECRET}


def test_a_sealed_half_is_not_legible_at_rest():
    stored = seal([{"text": SECRET}])
    assert SECRET not in stored and "zebra" not in stored
    assert [item.open() for item in unseal(stored)] == [{"text": SECRET}]


def test_loading_seals_the_held_out_half_before_anything_can_see_it(prompt_file):
    prompts = phrasing.load(prompt_file)
    assert [prompt["split"] for prompt in prompts.dev] == ["dev"] * 6
    assert len(prompts.held_out) == 2 and all(isinstance(prompt, Sealed) for prompt in prompts.held_out)
    assert SECRET not in repr(prompts)


def test_every_evaluation_of_a_held_out_half_is_counted(records):
    assert evaluations("phrasing") == 0
    assert count_evaluation("phrasing", "phrasing-final") == 1
    assert count_evaluation("changes", "changes-final") == 1
    assert count_evaluation("phrasing", "phrasing-final-2") == 2
    assert evaluations("phrasing") == 2 and evaluations("changes") == 1
    lines = [json.loads(line) for line in (records / heldout.LEDGER).read_text(encoding="utf-8").splitlines()]
    assert [(entry["set"], entry["evaluation"], entry["run"]) for entry in lines] == [
        ("phrasing", 1, "phrasing-final"),
        ("changes", 1, "changes-final"),
        ("phrasing", 2, "phrasing-final-2"),
    ]
    assert all(entry["at"] and entry["code"] for entry in lines)


def test_evaluations_recorded_before_the_ledger_count_too(records):
    # The record of the first phrasing measurements holds both halves under two labels.
    write_json(records / "phrasing.json", {"before": {"dev": {}, "test": {}}, "after": {"dev": {}, "test": {}}})
    assert phrasing.recorded_evaluations() == 2
    assert count_evaluation("phrasing", "phrasing-final", earlier=phrasing.recorded_evaluations()) == 3


# --- the measure ---------------------------------------------------------------------------


def test_a_prompt_is_right_if_every_rule_of_its_activity_arrives():
    bench = Scripted({"a": {1, 2, 9}, "b": {1}, "c": set()})
    code = {"kind": "work", "activity": "code"}
    assert phrasing.read_verdict({**code, "text": "a"}, bench) == {"right": True, "with_rules": True, "missing": []}
    assert phrasing.read_verdict({**code, "text": "b"}, bench) == {"right": False, "with_rules": True, "missing": [2]}
    assert phrasing.read_verdict({**code, "text": "c"}, bench) == {"right": False, "with_rules": False, "missing": [1, 2]}
    # A prompt that needs no rules is never "right"; what counts for it is whether a rule arrived.
    assert phrasing.read_verdict({"kind": "chat", "activity": "", "text": "a"}, bench)["with_rules"] is True


def test_counts_per_kind_with_fact_questions_apart_from_chat_and_off_topic():
    dev = [prompt for prompt in PROMPTS if prompt["split"] == "dev"]
    bench = Scripted(
        {
            dev[0]["text"]: {1, 2},  # work/code: both code rules
            dev[1]["text"]: {3},  # work/test: one of two test rules
            dev[2]["text"]: {7, 8, 1},  # howto/operations: both, and a code rule besides
            dev[3]["text"]: set(),  # fact
            dev[4]["text"]: set(),  # chat
            dev[5]["text"]: {1, 2},  # offtopic: taken for work
        }
    )
    counted = phrasing.measure(dev, bench)
    assert counted["prompts"] == 6
    assert counted["kinds"] == {"chat": 1, "fact": 1, "howto": 1, "offtopic": 1, "work": 2}
    read = counted["read_path"]
    assert (read["needing_rules_right"]["count"], read["needing_rules_right"]["of"]) == (2, 3)
    assert read["needing_rules_right"]["ci95"] == list(wilson(2, 3))
    assert (read["work_right"]["count"], read["work_right"]["of"]) == (1, 2)
    assert (read["howto_right"]["count"], read["howto_right"]["of"]) == (1, 1)
    assert (read["needing_rules_right_en"]["count"], read["needing_rules_right_en"]["of"]) == (2, 2)
    assert (read["needing_rules_right_de"]["count"], read["needing_rules_right_de"]["of"]) == (0, 1)
    assert (read["fact_with_rules"]["count"], read["fact_with_rules"]["of"]) == (0, 1)
    assert (read["chat_and_offtopic_with_rules"]["count"], read["chat_and_offtopic_with_rules"]["of"]) == (1, 2)
    assert (read["others_with_rules"]["count"], read["others_with_rules"]["of"]) == (1, 3)
    assert set(counted["estimate_alone"]) == set(read)


def test_a_measured_half_is_numbers_only():
    held_out = [Sealed(prompt) for prompt in PROMPTS if prompt["split"] == "test"]
    counted = phrasing.measure(held_out, Scripted({}))
    assert counted["prompts"] == 2
    assert SECRET not in json.dumps(counted)


def test_the_graph_holds_two_rules_per_activity_at_the_project(home):
    bench = phrasing.build(home, HashEmbedder())
    try:
        assert {activity: len(ids) for activity, ids in bench.rules.items()} == {"code": 2, "test": 2, "versioning": 2, "operations": 2}
        graph = bench.service.graph(phrasing.GRAPH)
        project = graph.default_focus()
        assert {statement.node for statement in graph.store.statements_for(None)} == {project}
        assert graph.store.counts()["statements_active"] == len(phrasing.RULES) + len(phrasing.FACTS)
        # The product's promise the set is about: a plain instruction gets the rules of its activity,
        # an acknowledgement gets nothing.
        plain = {"text": "Implement retry handling for the upload", "kind": "work", "activity": "code", "language": "en"}
        assert phrasing.read_verdict(plain, bench)["right"] is True
        assert phrasing.read_verdict({"text": "ok thanks", "kind": "chat", "activity": "", "language": "en"}, bench)["with_rules"] is False
    finally:
        bench.close()


# --- the command ---------------------------------------------------------------------------


@pytest.fixture
def phrasing_command(monkeypatch, tmp_path, prompt_file):
    monkeypatch.setattr(cli, "worlds_dir", lambda: prompt_file.parent)
    return prompt_file


def test_without_final_the_held_out_half_is_never_opened(records, phrasing_command, monkeypatch, capsys):
    monkeypatch.setattr(Sealed, "open", lambda self: pytest.fail("the held-out half was opened"))
    assert cli.main(["phrasing", "--failures"]) == 0
    result = json.loads((records / "phrasing.json").read_text(encoding="utf-8"))
    assert "held_out" not in result and "held_out_evaluation" not in result
    assert result["dev"]["prompts"] == 6
    assert not (records / heldout.LEDGER).exists()
    assert SECRET not in capsys.readouterr().out


def test_final_measures_the_held_out_half_as_numbers_and_counts_the_evaluation(records, phrasing_command, capsys):
    assert cli.main(["phrasing", "--final", "--failures", "--label", "final"]) == 0
    assert cli.main(["phrasing", "--final", "--no-save"]) == 0  # looking without storing is looking all the same
    printed = capsys.readouterr().out
    stored = (records / "phrasing-final.json").read_text(encoding="utf-8")
    result = json.loads(stored)
    assert result["held_out"]["prompts"] == 2 and result["held_out_evaluation"] == 1
    assert SECRET not in stored and SECRET not in printed
    assert "evaluation number 1 of this half" in printed and "evaluation number 2 of this half" in printed
    assert evaluations("phrasing") == 2
