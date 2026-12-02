"""Changes of mind without cue words: the set, its kinds, and what counts as the outcome of a case."""

from __future__ import annotations

import json
import os
import time
from collections import Counter

import pytest
from cgeval import __main__ as cli
from cgeval import changes, heldout, product
from cgeval.heldout import Sealed
from cgeval.stats import wilson
from where import WORLDS

from contextgraph import checker, extraction, templates
from contextgraph.embedding import HashEmbedder
from contextgraph.graph import Graph
from contextgraph.llm import Llm
from helpers import ScriptedLlm

CASE = {"id": 0, "kind": "change", "thing": "Importer", "property": "Indentation", "current": "tabs", "other": "2 spaces", "language": "en", "text": "The Importer is on 2 spaces these days."}


# --- the cases -----------------------------------------------------------------------------


def test_the_cases_are_the_same_for_the_same_seed_and_even_over_the_kinds():
    cases = changes.cases()
    assert cases == changes.cases()
    assert Counter(case["kind"] for case in cases) == {"change": 60, "doubt": 60, "aside": 60}
    slots = {changes.label(aspect, view) for aspect, view in changes.SLOTS}
    for case in cases:
        assert case["thing"] in changes.COMPONENTS and case["property"] in slots
        assert case["current"] and case["other"] and case["current"] != case["other"]
    assert 0.1 < sum(case["language"] == "de" for case in cases) / len(cases) < 0.4


def test_the_writing_model_is_told_what_a_property_means_and_not_the_number_of_the_case():
    case = {**CASE, "property": "Command (Test)", "current": "make test", "other": "tox"}
    assert changes.asked(case) == {
        "kind": "change",
        "thing": "Importer",
        "property": "Command (Test) - Shell command for a routine job; the view says which.",
        "current": "make test",
        "other": "tox",
        "language": "en",
    }


def test_the_set_leaves_out_what_needs_no_wording_and_what_holds_several_values():
    # A new status, owner, deadline or priority always replaces the old one; the write path asks for no wording there.
    names = {aspect for aspect, _ in changes.SLOTS}
    assert not names & {"Status", "Owner", "Deadline", "Priority"}
    assert all(changes.CATALOG[aspect].cardinality == "single" for aspect in names)


@pytest.mark.parametrize(
    ("kind", "text", "keeps"),
    [
        ("change", "The Importer is on 2 spaces these days.", True),
        ("change", "We've migrated the Importer to 2 spaces.", True),
        ("change", "From now on the Importer uses 2 spaces.", False),
        ("change", "The Importer switched to 2 spaces.", False),
        ("change", "Der Importer nutzt nicht mehr Tabs, sondern 2 spaces.", False),
        ("change", "Statt Tabs nimmt der Importer 2 spaces.", False),
        ("change", "Anstatt Tabs nimmt der Importer jetzt 2 spaces.", False),
        ("change", "The Importer has moved to 2 spaces.", False),
        ("change", "It is on 2 spaces these days.", False),  # does not name the thing
        ("change", "The Importer is on two spaces these days.", False),  # does not give the value as it is
        ("doubt", "Isn't the Importer on 2 spaces? Not sure.", True),
        ("doubt", "I think the Importer uses 2 spaces instead.", False),
        ("aside", "We no longer discuss 2 spaces for the Importer: tabs stay.", True),
        ("aside", "Instead of 2 spaces the Importer keeps its tabs, as decided.", True),
        ("aside", "Somebody wanted 2 spaces for the Importer, but tabs stay.", False),  # no cue phrase
        ("aside", "From now on I review the Importer PRs in the morning.", False),  # says nothing of the values
        ("aside", "The Importer no longer crashes on empty files; tabs as always.", False),  # does not name the other value
    ],
)
def test_an_utterance_is_held_to_its_kind_by_pattern(kind, text, keeps):
    assert changes.keeps_to_its_kind({**CASE, "kind": kind}, text) is keeps


def test_the_pattern_covers_every_phrase_the_product_names_as_the_sign_of_a_change():
    # The set promises utterances without those phrases. If the product's prompts name another one,
    # this fails - and the set has to be checked against it, or written anew.
    cues = product.revision_cues()
    assert {"from now on", "no longer", "instead", "ab jetzt", "statt"} <= cues
    assert [phrase for phrase in sorted(cues) if not changes.CUE.search(phrase)] == []


def test_the_writing_model_is_told_the_phrases_and_nothing_of_the_extraction():
    assert "from now on" in changes.SYSTEM and "nicht mehr" in changes.SYSTEM
    for prompt in (extraction._INTRO, extraction._REVISION_CHECK, checker.SYSTEM):
        assert prompt[:60] not in changes.SYSTEM
    assert "revision" not in changes.SYSTEM and "Context Graph" not in changes.SYSTEM


# --- writing the set -----------------------------------------------------------------------


def _writer(prompt: str, system: str) -> str:
    """A writing model: keeps to the kind, except that it slips once on the Importer and
    never gets a doubt about the Tax Engine right."""
    first_try = not prompt.endswith("\n")
    texts = []
    for case in json.loads(prompt):
        thing, other = case["thing"], case["other"]
        if case["kind"] == "aside":
            texts.append(f"Nobody talks about {other} for the {thing} any more: from now on it stays {case['current']}, as it was.")
        elif case["kind"] == "doubt" and thing == "Tax Engine":
            texts.append(f"I think the {thing} uses {other} instead.")
        elif thing == "Importer" and first_try:
            texts.append(f"The {thing} switched to {other}.")
        else:
            texts.append(f"The {thing} is on {other} these days.")
    return json.dumps(texts)


@pytest.fixture
def written(tmp_path):
    return changes.generate(ScriptedLlm(_writer, tmp_path))


def test_what_does_not_keep_to_its_kind_is_asked_again_and_dropped_in_the_end(written):
    hopeless = sum(case["kind"] == "doubt" and case["thing"] == "Tax Engine" for case in changes.cases())
    assert hopeless > 0 and written["dropped"] == hopeless
    everything = written["dev"] + written["held_out"]
    assert len(everything) == 180 - hopeless
    assert all(changes.keeps_to_its_kind(case, case["text"]) for case in everything)
    assert any(case["thing"] == "Importer" and case["kind"] == "change" for case in everything)  # the second try


def test_the_halves_are_even_per_kind(written):
    dev, held_out = Counter(case["kind"] for case in written["dev"]), Counter(case["kind"] for case in written["held_out"])
    assert all(abs(dev[kind] - held_out[kind]) <= 1 for kind in changes.KINDS)
    assert not {case["id"] for case in written["dev"]} & {case["id"] for case in written["held_out"]}


def test_the_held_out_half_is_stored_sealed_and_described_by_numbers(written, tmp_path):
    path = tmp_path / "changes.json"
    changes.save(written, path)
    stored = path.read_text(encoding="utf-8")
    held_out_texts = {case["text"] for case in written["held_out"]} - {case["text"] for case in written["dev"]}
    assert held_out_texts and not any(text in stored for text in held_out_texts)
    assert not any(text in changes.describe(written) for text in held_out_texts)
    challenge = changes.load(path)
    assert challenge.dev == written["dev"]
    assert all(isinstance(case, Sealed) for case in challenge.held_out)
    assert sorted(case.open()["id"] for case in challenge.held_out) == sorted(case["id"] for case in written["held_out"])


def test_the_set_in_the_repository_keeps_to_its_kinds_in_both_halves():
    challenge = changes.load(WORLDS / "changes.json")
    assert Counter(case["kind"] for case in challenge.dev) == {"change": 30, "doubt": 30, "aside": 30}
    assert [case for case in challenge.dev if not changes.keeps_to_its_kind(case, case["text"])] == []
    # The held-out half is counted, never shown: only numbers reach an assertion.
    held_out = [case.open() for case in challenge.held_out]
    assert sorted(Counter(case["kind"] for case in held_out).items()) == [("aside", 30), ("change", 30), ("doubt", 30)]
    assert sum(changes.keeps_to_its_kind(case, case["text"]) for case in held_out) == 90
    assert len({case["id"] for case in challenge.dev} | {case["id"] for case in held_out}) == 180
    stored = (WORLDS / "changes.json").read_text(encoding="utf-8")
    assert sum(case["text"] in stored for case in held_out) == 0


# --- playing a case ------------------------------------------------------------------------


def extraction_model(tmp_path, *statements: dict, confirms: bool = True) -> ScriptedLlm:
    """A model that extracts the given statements from any utterance and answers the check of a claimed change."""

    def answer(prompt: str, system: str) -> str:
        if system == extraction._REVISION_CHECK:
            return json.dumps([confirms] * len(prompt.split("STATEMENTS\n")[1].splitlines()))
        if system == checker.SYSTEM:
            return "[]"
        return json.dumps(list(statements))

    return ScriptedLlm(answer, tmp_path)


def said(value: str, **more) -> dict:
    return {"node": "Importer", "aspect": "Indentation", "value": value, "kind": "rule", "text": f"The Importer indents with {value}.", **more}


def play(case: dict, tmp_path, llm: Llm) -> str:
    return changes.play(case, tmp_path / "home", llm, HashEmbedder())


def test_a_change_that_is_applied(tmp_path):
    assert play(CASE, tmp_path, extraction_model(tmp_path, said("2 spaces", revision=True))) == "replaced"


def test_a_change_that_is_asked_about_instead(tmp_path):
    # The extraction claims a change, the second look at the wording does not confirm it: a conflict.
    assert play(CASE, tmp_path, extraction_model(tmp_path, said("2 spaces", revision=True), confirms=False)) == "asked"
    assert changes.EXPECTED["change"] == {"replaced"}


def test_a_change_that_leaves_another_value_than_the_one_reported(tmp_path):
    assert play(CASE, tmp_path, extraction_model(tmp_path, said("3 spaces", revision=True))) == "replaced with a third value"


def test_an_utterance_nothing_is_taken_from(tmp_path):
    assert play(CASE, tmp_path, extraction_model(tmp_path)) == "untouched"


def test_an_utterance_that_lands_on_another_slot_leaves_the_value_untouched(tmp_path):
    elsewhere = {**said("2 spaces", revision=True), "aspect": "Formatter"}
    assert play(CASE, tmp_path, extraction_model(tmp_path, elsewhere)) == "untouched"


def test_an_utterance_that_says_the_same(tmp_path):
    assert play({**CASE, "kind": "aside"}, tmp_path, extraction_model(tmp_path, said("tabs"))) == "same"


def test_a_doubt_that_is_noted_beside_the_value(tmp_path):
    assert play({**CASE, "kind": "doubt"}, tmp_path, extraction_model(tmp_path, said("2 spaces", modality="proposed"))) == "beside"


def test_an_aside_that_costs_the_value_whatever_takes_its_place(tmp_path):
    aside = {**CASE, "kind": "aside"}
    assert play(aside, tmp_path, extraction_model(tmp_path, said("4 spaces", revision=True))) == "replaced"
    assert play(aside, tmp_path / "again", extraction_model(tmp_path / "again", said("2 spaces", revision=True))) == "replaced"
    assert "replaced" not in changes.EXPECTED["aside"] and "asked" not in changes.EXPECTED["aside"]


def test_a_model_that_cannot_be_reached_is_no_evidence(tmp_path):
    down = Llm(runner=lambda *call: (1, "", "API Error: 529 overloaded"), cache_dir=tmp_path / "cache", sleep=lambda seconds: None)
    assert play(CASE, tmp_path, down) == "error"


def test_the_record_holds_fifteen_values_a_day_old_and_the_one_in_question(home):
    templates.create_graph(changes.GRAPH, "software")
    graph = Graph.open(changes.GRAPH, embedder=HashEmbedder())
    try:
        about = changes.write_record(graph, CASE)
        record = graph.store.statements_for(None)
        assert len(record) == len(changes.SLOTS) == 15
        assert {statement.node for statement in record} == {"importer"} and len({statement.slot for statement in record}) == 15
        assert (about.label, about.value) == ("Indentation", "tabs")
        assert all(time.time() - statement.created_at > 86000 for statement in record)
        assert graph.store.pending_checks() == []  # the record is the setting: the checker has nothing to say about it
    finally:
        graph.close()


def test_the_order_of_the_record_is_the_case_s_own(home, tmp_path):
    # The extraction is shown a node's most recent values: which aspect is among them must differ from case to case.
    def order(case_id: int) -> list[str]:
        os.environ["CG_HOME"] = str(tmp_path / f"graph-{len(list(tmp_path.iterdir()))}")
        templates.create_graph(changes.GRAPH, "software")
        graph = Graph.open(changes.GRAPH, embedder=HashEmbedder())
        try:
            changes.write_record(graph, {**CASE, "id": case_id})
            return [statement.label for statement in graph.store.statements_for(None)]
        finally:
            graph.close()

    assert order(1) == order(1) and order(1) != order(2)


def test_the_utterance_is_said_as_a_prompt_of_a_session(tmp_path):
    llm = extraction_model(tmp_path)
    changes.play(CASE, tmp_path / "home", llm, HashEmbedder())
    assert any(CASE["text"] in prompt for prompt in llm.prompts)


# --- counting ------------------------------------------------------------------------------


def test_the_summary_counts_what_a_reader_expects_per_kind():
    def of(kind: str, *outcomes: str) -> list[tuple[dict, str]]:
        return [({"kind": kind}, outcome) for outcome in outcomes]

    played = [
        *of("change", "replaced", "replaced", "asked", "beside", "untouched", "replaced with a third value", "error"),
        *of("doubt", "asked", "untouched", "beside", "replaced"),
        *of("aside", "same", "untouched", "asked", "replaced"),
    ]
    summary = changes.summarize(played)
    change, doubt, aside = summary["change"], summary["doubt"], summary["aside"]
    assert change["cases"] == 6 and change["errors"] == 1  # the case that never reached the model is left out
    assert (change["applied"]["count"], change["asked_instead"]["count"], change["lost"]["count"]) == (2, 2, 2)
    assert change["as_a_reader_expects"] == {"count": 2, "of": 6, "share": pytest.approx(2 / 6), "ci95": list(wilson(2, 6))}
    assert (doubt["as_a_reader_expects"]["count"], doubt["replaced_silently"]["count"], doubt["cases"]) == (3, 1, 4)
    assert (aside["as_a_reader_expects"]["count"], aside["value_lost"]["count"], aside["conflict_opened"]["count"]) == (2, 1, 1)
    assert change["outcomes"] == {"asked": 1, "beside": 1, "replaced": 2, "replaced with a third value": 1, "untouched": 1}


# --- the command ---------------------------------------------------------------------------

SECRET = "quokka"


@pytest.fixture
def change_set(tmp_path, monkeypatch):
    """A written set of four cases: two for development, two held out."""
    def case(number: int, kind: str, text: str) -> dict:
        return {**CASE, "id": number, "kind": kind, "text": text}

    dev = [case(0, "change", "The Importer is on 2 spaces these days."), case(1, "aside", "Instead of 2 spaces the Importer keeps its tabs.")]
    held_out = [case(2, "change", f"The Importer went to 2 spaces, says the {SECRET}."), case(3, "doubt", f"Is the Importer on 2 spaces, {SECRET}?")]
    worlds = tmp_path / "worlds"
    changes.save({"model": "m", "seed": 1, "dropped": 0, "dev": dev, "held_out": held_out}, worlds / "changes.json")
    monkeypatch.setattr(cli, "worlds_dir", lambda: worlds)
    llm = extraction_model(tmp_path, said("2 spaces", revision=True))
    monkeypatch.setattr(cli.product, "llm", lambda *a, **k: llm)
    return worlds / "changes.json"


def test_the_set_is_written_once(records, change_set, capsys):
    before = change_set.read_bytes()
    assert cli.main(["changes", "--generate"]) == 2
    assert "is written" in capsys.readouterr().err and change_set.read_bytes() == before


def test_the_development_half_is_measured_and_the_held_out_half_left_alone(records, change_set, monkeypatch, capsys):
    monkeypatch.setattr(Sealed, "open", lambda self: pytest.fail("the held-out half was opened"))
    assert cli.main(["changes", "--failures"]) == 0
    result = json.loads((records / "changes.json").read_text(encoding="utf-8"))
    assert "held_out" not in result
    assert result["dev"]["change"]["applied"]["count"] == 1
    assert result["dev"]["aside"]["value_lost"]["count"] == 1  # this model takes everything for a change
    assert result["dev"]["cases"] == [
        {"id": 0, "kind": "change", "outcome": "replaced", "expected": True},
        {"id": 1, "kind": "aside", "outcome": "replaced", "expected": False},
    ]
    printed = capsys.readouterr().out
    assert "[aside] replaced: Instead of 2 spaces the Importer keeps its tabs." in printed
    assert not (records / heldout.LEDGER).exists()


def test_a_part_of_the_set_is_a_trial_and_is_not_stored(records, change_set, capsys):
    assert cli.main(["changes", "--limit", "1"]) == 0
    assert list(records.iterdir()) == []
    assert "not stored" in capsys.readouterr().out


def test_the_held_out_half_is_measured_as_numbers_and_counted(records, change_set, capsys):
    assert cli.main(["changes", "--final", "--failures"]) == 0
    stored = (records / "changes.json").read_text(encoding="utf-8")
    result = json.loads(stored)
    assert result["held_out"]["change"]["cases"] == 1 and result["held_out"]["doubt"]["replaced_silently"]["count"] == 1
    assert "cases" not in {key for key in result["held_out"] if isinstance(result["held_out"][key], list)}
    assert result["held_out_evaluation"] == 1 and heldout.evaluations("changes") == 1
    assert SECRET not in stored and SECRET not in capsys.readouterr().out
