"""Every acceptance measure, pinned on a hand-made world whose numbers can be counted by hand.

``tiny.by_hand`` puts the graph into a known state; the comments there say which
case each statement stands for. The counts asserted here follow from that list.
"""

from __future__ import annotations

import random
import statistics

import pytest
from cgeval import measure as measures
from cgeval.stats import bootstrap, wilson
from tiny import by_hand, open_tiny

from contextgraph.focus import focus_scope
from contextgraph.formatting import format_reading
from contextgraph.reader import Reading, Scored


@pytest.fixture
def run(home):
    opened = open_tiny(home)
    yield opened
    opened.close()


@pytest.fixture
def stored(run):
    return by_hand(run)


@pytest.fixture
def mapped(run, stored):
    return measures.mapping(run)


class ScriptedReader:
    """A reader that returns what a test tells it to, as real readings."""

    def __init__(self, run, answers: dict[str, list], milliseconds: dict[str, float] | None = None):
        self.graph = run.graph
        self.answers = answers
        self.milliseconds = milliseconds or {}
        self.asked: list[tuple[str, str | None]] = []
        self.sizes: list[int] = []

    def read(self, text: str, *, focus: str | None = None, **limits) -> Reading:
        self.asked.append((text, focus))
        reading = Reading(focus=focus_scope(self.graph.store, self.graph.default_focus()), explicit_focus=False)
        reading.statements = [Scored(statement, 1.0) for statement in self.answers.get(text, [])]
        reading.milliseconds = self.milliseconds.get(text, 0.0)
        self.sizes.append(len(format_reading(self.graph, reading)))
        return reading


# --- mapping -------------------------------------------------------------------------------


def test_mapping_picks_the_statement_that_carries_the_fact(run, stored, mapped):
    # The utterances of 5, 3, 10, 7 and 8 also produced a statement on the side.
    assert mapped[5].id == stored["s5"].id
    assert mapped[3].id == stored["s3"].id
    assert mapped[10].id == stored["s10"].id
    assert mapped[8].id == stored["s8"].id
    assert mapped[19] is None and mapped[22] is None


# --- placement -----------------------------------------------------------------------------


def test_placement_over_created_and_over_expected_nodes(run, stored):
    result = measures.placement(run)
    # 8 nodes expected; Kafka was never created, the CSV Parser hangs below the area instead of the Importer.
    assert (result["nodes_expected"], result["nodes_created"], result["nodes_correct"]) == (8, 7, 6)
    assert result["placement"] == pytest.approx(6 / 7)
    assert result["placement_of_all"] == pytest.approx(6 / 8)
    assert result["nodes_spurious"] == 1 and result["spurious"] == ["Public API"]
    assert result["wrong"] == ["CSV Parser: component below components, expected component below importer", "Kafka: not created"]
    assert result["proportions"]["placement"] == {"count": 6, "of": 7, "share": pytest.approx(6 / 7), "ci95": list(wilson(6, 7))}
    assert result["proportions"]["placement_of_all"]["of"] == 8


def test_an_orphan_counts_as_placed_only_with_its_unassigned_mark(run, stored):
    run.graph.store.mark_unassigned("upload-progress-bar", False)
    result = measures.placement(run)
    assert result["nodes_correct"] == 5
    assert "Upload progress bar: story below work, expected story below work" in result["wrong"]


# --- slots ---------------------------------------------------------------------------------


def test_slot_assignment_is_counted_over_pairs(run, stored, mapped):
    result = measures.slots(run, mapped)
    # 11 pairs share a slot in truth. 8 do in the graph too; 15 sits on another aspect and 19 and 22
    # were never stored. 7 and 8 share a slot only in the graph.
    assert result["slot_pairs"] == {"same_in_both": 8, "same_only_in_the_graph": 1, "same_only_in_truth": 3}
    assert result["slot_f1"] == pytest.approx(16 / 20)
    assert result["extracted"] == pytest.approx(22 / 24)
    assert result["node_correct"] == pytest.approx(22 / 24)
    assert result["aspect_correct"] == pytest.approx(20 / 24)
    assert result["value_correct"] == pytest.approx(21 / 24)
    assert result["free_aspects"] == 1
    assert result["proportions"]["aspect_correct"]["count"] == 20


# --- findings ------------------------------------------------------------------------------


def test_findings_as_the_acceptance_run_counted_them(run, stored, mapped):
    result = measures.findings(run, mapped)
    # A supersession counts if the old statement is superseded and the new one active - also 15,
    # whose old value gave way to something else. A contradiction counts if the pair ever shared a conflict.
    assert result["supersessions_detected"] == pytest.approx(3 / 3)
    assert result["contradictions_detected"] == pytest.approx(3 / 5)
    assert result["findings_detected"] == pytest.approx(6 / 8)
    assert result["duplicates_merged"] == pytest.approx(2 / 3)
    assert result["missed"] == [
        "contradict #17 (Importer / Formatter): old superseded, new active",
        "contradict #19: statement missing",
        "duplicate #21 (E-104 Bulk upload / Priority): old active, new active",
    ]
    # 12 pairs carry a flag; 6 of them the truth does not pair at all.
    assert (result["flagged"], result["false"]) == (12, 6)
    assert result["false_alarms"] == pytest.approx(6 / 12)
    assert len(result["false_alarm_details"]) == 6
    assert result["proportions"]["false_alarms"]["ci95"] == list(wilson(6, 12))
    assert result["proportions"]["findings_detected"]["of"] == 8


def test_findings_counted_strictly(run, stored, mapped):
    result = measures.findings(run, mapped)
    # 13 was replaced at once, 14 through a statement in between; the old value of 15 gave way to
    # something that never led to the new one.
    assert result["supersessions_detected_strict"] == pytest.approx(2 / 3)
    assert result["supersessions_replaced_directly"] == 1
    # 16 is an open conflict and a person decided 23; the conflict of 18 was closed by the write path.
    assert result["contradictions_detected_strict"] == pytest.approx(2 / 5)
    assert result["findings_detected_strict"] == pytest.approx(4 / 8)
    assert [line.split(" (")[0].split(":")[0] for line in result["missed_strict"]] == [
        "supersede #15",
        "contradict #17",
        "contradict #18",
        "contradict #19",
    ]


def test_a_flag_of_the_wrong_kind_on_a_planted_pair_is_a_false_alarm_when_counted_strictly(run, stored, mapped):
    result = measures.findings(run, mapped)
    # The 6 unplanned pairs, the contradiction that was applied as a replacement (17) and the
    # duplicate that stands in a conflict (21).
    assert result["false_strict"] == 8
    assert result["false_alarms_strict"] == pytest.approx(8 / 12)
    kinds = [line.split(": ")[1].split(" - ")[0] for line in result["flags_of_the_wrong_kind"]]
    assert [line.split(" (")[0] for line in result["flags_of_the_wrong_kind"]] == ["contradict #17", "duplicate #21"]
    assert kinds == ["replaced", "in a conflict"]
    assert result["proportions"]["false_alarms_strict"] == {"count": 8, "of": 12, "share": pytest.approx(8 / 12), "ci95": list(wilson(8, 12))}


def test_what_a_person_decided_is_not_held_against_the_system(run, stored, mapped):
    # 23: a conflict, decided by a person, the loser rejected in favour of the winner. Both flags
    # stand on the pair and neither is a false alarm.
    result = measures.findings(run, mapped)
    pair = f"#{stored['s10'].id} "
    assert not any(pair in line for line in result["flags_of_the_wrong_kind"])
    assert not any(pair in line for line in result["false_alarm_details"])


def test_open_and_closed_conflicts_are_told_apart(run, stored, mapped):
    assert measures.findings(run, mapped)["conflicts"] == {"open": 3, "closed_by_the_write_path": 1, "decided_by_a_person": 1}


def test_a_supersession_that_became_a_conflict_is_missed_and_a_wrong_flag(run, stored, mapped):
    store = run.graph.store
    store.set_status(stored["s1"].id, "active")
    store.open_conflict("supersession", [stored["s1"].id, stored["s13"].id], "the new statement is not younger")
    result = measures.findings(run, mapped)
    assert result["supersessions_detected"] == pytest.approx(2 / 3)
    assert result["supersessions_detected_strict"] == pytest.approx(1 / 3)
    assert result["supersessions_replaced_directly"] == 0
    assert any(line.startswith("supersede #13") and "in a conflict" in line for line in result["flags_of_the_wrong_kind"])
    assert result["false_strict"] == 9


def test_a_change_merged_into_what_replaced_the_old_value_was_applied(run, stored, mapped):
    # The new value had been said before the planted change repeated it: the change is merged
    # into the statement that replaced the old one.
    store = run.graph.store
    store.set_status(stored["s1"].id, "superseded", replaced_by=stored["between"].id)
    store.set_status(stored["s13"].id, "merged", replaced_by=stored["between"].id)
    result = measures.findings(run, mapped)
    assert result["supersessions_detected_strict"] == pytest.approx(2 / 3)
    assert result["supersessions_detected"] == pytest.approx(2 / 3)  # the first definition wants the new one active


def test_nothing_planted_and_nothing_flagged_is_no_division_by_zero(home):
    run = open_tiny(home)
    try:
        run.world.statements = [s for s in run.world.statements if s.role == "base"]
        result = measures.findings(run, measures.mapping(run))
    finally:
        run.close()
    assert result["findings_detected"] == 1.0 and result["false_alarms"] == 0.0
    assert result["proportions"]["false_alarms"]["share"] is None


# --- reading -------------------------------------------------------------------------------


def test_reading_counts_questions_and_rule_groups(run, stored, mapped):
    world = run.world
    questions = [question.text for question in world.questions]
    orders = [order.text for order in world.work_orders]
    reader = ScriptedReader(
        run,
        {
            questions[0]: [stored["s3"]],  # the expected statement
            questions[1]: [stored["s21"]],  # another statement of the slot, in another spelling
            questions[2]: [stored["s9"]],  # its statement was never stored
            orders[0]: [stored["s13"], stored["s17"]],  # two of three groups; the third was never stored
            orders[1]: [],
        },
        dict(zip(questions + orders, (1.0, 2.0, 3.0, 4.0, 5.0), strict=True)),
    )
    run.service.reader = lambda graph: reader
    result = measures.reading(run, mapped)
    assert result["questions"] == pytest.approx(1 / 3)
    assert result["questions_by_value"] == pytest.approx(1 / 3)
    assert result["work_orders"] == pytest.approx(2 / 4)
    assert result["work_orders_mean"] == pytest.approx((2 / 3 + 0) / 2)
    assert result["missed_questions"] == [
        "How urgent is E-104? -> E-104 Bulk upload / Priority = high",
        "How do we write commit messages? -> Lumen Platform / Commit Format = ticket id as prefix",
    ]
    assert (result["latency_p50_ms"], result["latency_p95_ms"]) == (3.0, 5.0)
    assert result["chars_median"] == statistics.median(reader.sizes)
    assert result["chars_max"] == max(reader.sizes) and result["chars_p95"] == max(reader.sizes)
    assert result["statements_injected_mean"] == pytest.approx(5 / 5)
    # Questions are read without a focus; a work order in focus is read at its unit.
    assert reader.asked == [(questions[0], None), (questions[1], None), (questions[2], None), (orders[0], "importer"), (orders[1], None)]
    groups = result["proportions"]["work_orders"]
    assert (groups["count"], groups["of"]) == (2, 4)
    assert groups["ci95"] == list(wilson(2, 4))
    assert groups["ci95_by_order"] == list(bootstrap([(2, 3), (0, 1)], random.Random(3)))


def test_noise_counts_prompts_that_received_something(run, stored):
    reader = ScriptedReader(run, {"tell me a joke": [stored["s0"], stored["s9"]], "how do I exit vim?": [stored["s0"]]})
    run.service.reader = lambda graph: reader
    result = measures.noise(run)
    assert len(reader.asked) == len(measures.NOISE_PROMPTS) == 20
    assert result["noise_prompts_with_injection"] == pytest.approx(2 / 20)
    assert result["noise_statements_mean"] == pytest.approx(3 / 20)
    assert result["proportions"]["noise_prompts_with_injection"]["count"] == 2


# --- the whole measurement -----------------------------------------------------------------


def test_measure_is_one_flat_result_with_every_proportion_counted(run, stored):
    result = measures.measure(run)
    assert result["world"] == "tiny" and result["statements"] == 24
    expected = {
        "placement", "placement_of_all", "extracted", "node_correct", "aspect_correct", "value_correct",
        "findings_detected", "supersessions_detected", "contradictions_detected", "duplicates_merged", "false_alarms",
        "findings_detected_strict", "supersessions_detected_strict", "contradictions_detected_strict", "false_alarms_strict",
        "questions", "questions_by_value", "work_orders", "noise_prompts_with_injection",
    }  # fmt: skip
    assert set(result["proportions"]) == expected
    for name, counted in result["proportions"].items():
        assert counted["share"] == pytest.approx(result[name]), name
        assert counted["ci95"][0] <= counted["share"] <= counted["ci95"][1], name
    assert result["counts"]["conflicts_open"] == 3
    assert set(result["checks"]) == {"open_conflicts_with_fewer_than_two_active", "replacements_across_slots"}


def test_targets_by_both_definitions(run, stored):
    result = measures.measure(run)
    result.update(placement=0.96, placement_of_all=0.94, findings_detected=0.91, false_alarms=0.04)
    result.update(findings_detected_strict=0.91, false_alarms_strict=0.06, slot_f1=0.95, questions=1.0, work_orders=0.9)
    result.update(latency_p95_ms=50.0, chars_median=3000)
    assert measures.passed(result) == dict.fromkeys(("placement", "slot_f1", "findings", "questions", "work_orders", "latency", "chars"), True)
    strict = measures.passed_strict(result)
    assert strict["placement"] is False and strict["findings"] is False
    assert all(strict[name] for name in ("slot_f1", "questions", "work_orders", "latency", "chars"))
    result.update(findings_detected=0.89)
    assert measures.passed(result)["findings"] is False
