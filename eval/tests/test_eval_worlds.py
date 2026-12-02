"""The worlds: the generator still builds the committed truth, and the truth written without a model still measures perfect."""

from __future__ import annotations

import dataclasses

from cgeval import measure as measures
from cgeval.checks import violated
from cgeval.pipeline import run_truth
from cgeval.world import WORLDS as SEEDS
from cgeval.world import World, generate
from where import WORLDS

from contextgraph.embedding import HashEmbedder
from contextgraph.llm import Llm


def _no_model(*call):
    raise AssertionError("a truth run must not ask a model")


def test_the_generator_builds_the_truth_of_the_committed_development_world():
    # Same arguments, same world: every recorded result on it stays comparable only as long as this holds.
    committed = World.load(WORLDS / "dev.json")
    generated = generate("dev", *SEEDS["dev"])
    assert generated.scaffold_yaml == committed.scaffold_yaml and generated.ontology_yaml == committed.ontology_yaml
    assert generated.nodes == committed.nodes
    said = [dataclasses.replace(statement, utterance="") for statement in committed.statements]
    assert generated.statements == said
    assert [(q.id, q.statement) for q in generated.questions] == [(q.id, q.statement) for q in committed.questions]
    assert [dataclasses.replace(order, text="") for order in committed.work_orders] == generated.work_orders


def test_the_truth_of_a_world_written_without_a_model_measures_perfect_on_the_write_side(home):
    world = generate("dev", *SEEDS["dev"])
    run = run_truth(world, home, embedder=HashEmbedder(), llm=Llm(runner=_no_model))
    try:
        result = measures.measure(run)
    finally:
        run.close()
    assert result["placement"] == result["placement_of_all"] == 1.0
    assert result["slot_f1"] == 1.0 and result["extracted"] == 1.0
    assert result["findings_detected"] == result["findings_detected_strict"] == 1.0
    assert result["supersessions_replaced_directly"] == 18
    assert result["duplicates_merged"] == 1.0
    assert result["false_alarms"] == result["false_alarms_strict"] == 0.0 and result["flagged"] == 34
    assert result["conflicts"] == {"open": 16, "closed_by_the_write_path": 0, "decided_by_a_person": 0}
    assert violated(result["checks"]) == []
    assert all(measures.passed_strict(result)[name] for name in ("placement", "slot_f1", "findings"))
