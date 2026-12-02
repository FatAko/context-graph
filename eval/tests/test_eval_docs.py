"""The document layer, measured on notes made of a world's utterances."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from cgeval import __main__ as cli
from cgeval import docs
from tiny import world as tiny_world

from contextgraph.embedding import HashEmbedder


@pytest.fixture
def spoken():
    """The tiny world with an utterance for every statement."""
    world = tiny_world()
    for statement in world.statements:
        name = world.nodes[statement.node].name
        statement.utterance = f"For {name} the {statement.aspect.lower()} is {statement.value}, noted as number {statement.id}."
    return world


def test_the_notes_are_one_document_per_node_and_one_section_per_speaker(spoken):
    spoken.statements[1].author = "Marek"
    notes = docs.notes(spoken)
    assert set(notes) == {f"notes/{node}.md" for node in ("lumen-platform", "importer", "billing-api", "csv-parser", "e-104")}
    importer = notes["notes/importer.md"]
    assert importer.startswith("# Notes on Importer\n\n## ")
    assert importer.count("## Dana") == 1 and importer.count("## Marek") == 1
    assert all(statement.utterance in importer for statement in spoken.statements if statement.node == "importer")


def test_documents_are_measured_once_assigned_and_once_loose(spoken, home):
    result = docs.measure(spoken, home, HashEmbedder())
    assert result["questions"] == 3 and set(docs.VARIANTS) <= set(result)
    assigned, loose = (result[name] for name in docs.VARIANTS)
    assert assigned["documents"] == loose["documents"] == 5
    assert assigned["sections"] == loose["sections"] == 5
    for row in (assigned, loose):
        for name in ("answer_document_offered", "answer_section_offered", "answer_section_offered_first", "questions_offered_any_section"):
            assert row[name]["of"] == 3 and 0 <= row[name]["count"] <= 3
        assert row["answer_section_offered_first"]["count"] <= row["answer_section_offered"]["count"] <= row["answer_document_offered"]["count"]
        assert row["noise_prompts_offered_a_section"]["of"] == 20


def test_only_the_section_that_holds_the_answer_counts(spoken, home, monkeypatch):
    # Each question of the tiny world is answered by one utterance; a reader that offers the notes
    # of another node, or nothing, has not found it.
    answers = {question.text: spoken.statement(question.statement) for question in spoken.questions}

    class Reader:
        def read(self, text: str):
            truth = answers.get(text)
            if truth is None:
                return SimpleNamespace(sections=[])
            right = SimpleNamespace(document=f"notes/{truth.node}.md", text=f"before\n\n{truth.utterance}\n\nafter")
            beside = SimpleNamespace(document=f"notes/{truth.node}.md", text="what somebody else said about it")
            wrong = SimpleNamespace(document="notes/kafka.md", text=truth.utterance)
            offered = {0: [(right, 0.9)], 1: [(wrong, 0.9), (right, 0.5)], 2: [(beside, 0.9)]}[list(answers).index(text)]
            return SimpleNamespace(sections=offered)

    monkeypatch.setattr("contextgraph.service.core.Service.reader", lambda self, graph: Reader())
    row = docs.variant(spoken, home, assigned=True, embedder=HashEmbedder())
    # The third question is offered the right document, but another of its sections.
    assert row["answer_document_offered"]["count"] == 3
    assert (row["answer_section_offered"]["count"], row["answer_section_offered_first"]["count"]) == (2, 1)
    assert row["questions_offered_any_section"]["count"] == 3
    assert row["noise_prompts_offered_a_section"]["count"] == 0


def test_the_documents_command_stores_its_result_under_the_world(records, monkeypatch, tmp_path, spoken, capsys):
    worlds = tmp_path / "worlds"
    worlds.mkdir()
    spoken.save(worlds / "dev.json")
    monkeypatch.setattr(cli, "worlds_dir", lambda: worlds)
    assert cli.main(["documents", "dev"]) == 0
    assert (records / "dev-documents.json").is_file()
    assert "documents assigned to nothing" in capsys.readouterr().out
