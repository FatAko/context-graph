"""The numbers of the report: every name it has always used keeps its value, and what was added has names of its own."""

from __future__ import annotations

import json
import re
import shutil

import make_numbers
import pytest
from where import PAPER, RECORDED

_MACRO = re.compile(r"^\\newcommand\{\\(\w+)\}\{(.*)\}$")


def _macros(text: str) -> dict[str, str]:
    return dict(match.groups() for line in text.splitlines() if (match := _MACRO.match(line)))


@pytest.fixture
def written(tmp_path, monkeypatch):
    """Run the script on a results folder and return the macros it writes."""

    def write(results=RECORDED) -> dict[str, str]:
        monkeypatch.setattr(make_numbers, "RESULTS", results)
        monkeypatch.setattr(make_numbers, "HERE", tmp_path)
        monkeypatch.setattr(make_numbers, "collected", lambda folder: 421 if folder == "tests" else 150)
        make_numbers.main()
        return _macros((tmp_path / "numbers.tex").read_text(encoding="utf-8"))

    return write


@pytest.fixture
def results(tmp_path):
    """A copy of the recorded results that a test may add to."""
    folder = tmp_path / "results"
    shutil.copytree(RECORDED, folder)
    return folder


def _add(results, name: str, content: dict) -> None:
    (results / f"{name}.json").write_text(json.dumps(content), encoding="utf-8")


def _counted(count: int, of: int) -> dict:
    return {"count": count, "of": of, "share": count / of, "ci95": [0.1, 0.9]}


def test_every_name_the_report_uses_keeps_its_value(written):
    committed = _macros((PAPER / "numbers.tex").read_text(encoding="utf-8"))
    now = written()
    assert len(committed) > 150
    changed = {name: (value, now.get(name)) for name, value in committed.items() if name not in ("Stand", "NTests") and now.get(name) != value}
    assert changed == {}
    assert now["NTests"] == "421" and now["NTestsEval"] == "150"


def test_a_macro_name_is_letters_only(written):
    assert [name for name in written() if not name.isalpha()] == []


def test_the_recorded_proportions_come_with_count_denominator_and_interval(written):
    now = written()
    assert (now["AccFindings"], now["AccFindingsCount"], now["AccFindingsOf"], now["AccFindingsCI"]) == ("91{,}2", "31", "34", r"[77;\,97]")
    assert (now["AccOrdersCount"], now["AccOrdersOf"], now["AccOrdersCI"]) == ("259", "284", r"[87{,}3;\,94]")
    assert (now["AccFalseCount"], now["AccFalseOf"], now["AccFalseCI"]) == ("4", "36", r"[4{,}4;\,25{,}3]")
    assert (now["AccPlacementAll"], now["AccPlacementAllCount"], now["AccPlacementAllOf"]) == ("97{,}8", "45", "46")
    assert now["AccPlacementAllCI"] == r"[88{,}7;\,99{,}6]"
    assert (now["AccQuestionsCount"], now["AccQuestionsOf"], now["AccQuestionsCI"]) == ("60", "60", r"[94;\,100]")
    assert (now["CtlFindingsCount"], now["CtlFindingsOf"], now["CtlOrdersCount"]) == ("32", "34", "256")
    assert (now["DevFindingsCount"], now["DevFalseCount"], now["DevFalseOf"]) == ("34", "0", "35")


def test_a_record_gives_a_floor_for_the_strict_false_alarms_and_no_more(written):
    now = written()
    assert (now["AccFalseStrictAtLeast"], now["AccFalseStrictAtLeastCount"]) == ("13{,}9", "5")
    # The exact count needs the graph of the run; nobody has measured it into the repository yet.
    assert now["AccFalseStrict"] == "??" and now["AccFalseStrictCount"] == "??"


def test_the_first_phrasing_numbers_per_kind(written):
    now = written()
    assert (now["PhrAfterTestNeedingCount"], now["PhrAfterTestNeedingOf"], now["PhrAfterTestNeedingCI"]) == ("35", "36", r"[85{,}8;\,99{,}5]")
    assert (now["PhrAfterTestChatOfftopic"], now["PhrAfterTestChatOfftopicCount"], now["PhrAfterTestChatOfftopicOf"]) == ("57{,}1", "4", "7")
    assert (now["PhrAfterTestFactCount"], now["PhrAfterTestFactOf"]) == ("0", "13")
    assert now["PhrHeldOutEvaluations"] == "2"
    assert now["PhrAfterTest"] == "97{,}2" and now["PhrAfterTestFalse"] == "20"  # the names as they always were


def test_what_a_kept_graph_says_under_the_strict_definitions(written, results):
    _add(results, "acceptance-control-remeasured", {
        "proportions": {"false_alarms_strict": _counted(6, 37), "findings_detected_strict": _counted(32, 34), "work_orders": {**_counted(256, 284), "ci95_by_order": [0.846, 0.943]}},
        "supersessions_replaced_directly": 17,
        "checks": {"open_conflicts_with_fewer_than_two_active": {"count": 0}, "replacements_across_slots": {"count": 4}},
    })  # fmt: skip
    now = written(results)
    assert (now["CtlFalseStrict"], now["CtlFalseStrictCount"], now["CtlFalseStrictOf"]) == ("16{,}2", "6", "37")
    assert (now["CtlFindingsStrictCount"], now["CtlSupersessionsDirect"]) == ("32", "17")
    assert now["CtlOrdersCIByOrder"] == r"[84{,}6;\,94{,}3]"
    assert (now["CtlChecksShortConflicts"], now["CtlChecksAcrossSlots"]) == ("0", "4")
    assert now["CtlFalse"] == "10{,}8" and now["CtlFalseCount"] == "4"  # the recorded definition stays beside it


def test_the_origins_of_conflicts_as_recorded_and_as_the_kept_graph_has_them(written, results):
    _add(results, "scale-remeasured", {
        "conflicts_by_origin": {"checker, one node": 51, "checker, two nodes": 2, "slot check, one node": 167},
        "checks": {"open_conflicts_with_fewer_than_two_active": {"count": 3}, "replacements_across_slots": {"count": 22}},
        "unassigned_possible_for": [], "unassigned_share": None, "read_ms_p95": 29.09, "read_formatted_ms_p95": 29.15,
        "hook": {"hook_ms": {"p50": 107.2, "p95": 126.78}, "hook_unbound_ms": {"p50": 62.78, "p95": 65.22}},
    })  # fmt: skip
    now = written(results)
    assert (now["ScaleConflictsSlot"], now["ScaleConflictsChecker"]) == ("168", "52")
    assert (now["ScaleAgainConflictsSlot"], now["ScaleAgainConflictsChecker"]) == ("167", "53")
    assert (now["ScaleAgainChecksShortConflicts"], now["ScaleAgainChecksAcrossSlots"]) == ("3", "22")
    assert (now["ScaleAgainHookPfifty"], now["ScaleAgainHookPninetyfive"], now["ScaleAgainHookUnboundPfifty"]) == ("107", "127", "63")
    assert now["ScaleAgainUnassigned"] == "??" and now["ScaleAgainUnassignedTypes"] == "--"


def test_the_control_measurements_of_the_final_code_have_names_of_their_own(written, results):
    final = json.loads((RECORDED / "acceptance-control.json").read_text(encoding="utf-8"))
    final["proportions"] = {"false_alarms_strict": _counted(2, 40), "findings_detected": _counted(33, 34), "placement_of_all": _counted(46, 46)}
    _add(results, "acceptance-pipeline-final", final)
    _add(results, "phrasing-final", {"held_out_evaluation": 3, "dev": {"prompts": 61}, "held_out": {"prompts": 56, "read_path": {"needing_rules_right": _counted(34, 36)}, "estimate_alone": {"needing_rules_right": _counted(35, 36)}}})
    _add(results, "changes-final", {"held_out_evaluation": 1, "dev": {"change": {"applied": _counted(25, 30)}, "doubt": {"replaced_silently": _counted(3, 30)}}})
    _add(results, "dev-documents-final", {"assigned to their node": {"documents": 47, "sections": 134, "answer_section_offered": _counted(25, 60), "answer_document_offered": _counted(55, 60)}})
    _add(results, "scale-final", {"unassigned_possible_for": ["task"], "unassigned_share": 0.04, "unassigned_among_those_types": _counted(13, 50)})
    now = written(results)
    assert (now["FinFalse"], now["FinFalseStrict"], now["FinFalseStrictCount"], now["FinFindingsCount"]) == ("10{,}8", "5", "2", "33")
    assert (now["PhrFinEvaluation"], now["PhrFinTestNeedingCount"], now["PhrFinTestEstimateNeedingCount"], now["PhrFinDevN"]) == ("3", "34", "35", "61")
    assert (now["ChgDevApplied"], now["ChgDevAppliedCount"], now["ChgDevDoubtReplacedCount"], now["ChgTestApplied"]) == ("83{,}3", "25", "3", "??")
    assert (now["DevDocAssignedOfferedCount"], now["DevDocAssignedDocumentCount"], now["DevDocAssignedSections"]) == ("25", "55", "134")
    assert (now["ScaleFinUnassigned"], now["ScaleFinUnassignedTypes"], now["ScaleFinUnassignedAmongCount"]) == ("4", "task", "13")
    assert now["DevFinFalseStrict"] == "??"  # not measured: never a number


def test_controls_and_labelled_runs_do_not_pass_for_the_recorded_benefit_run(written, results):
    for name in ("benefit-claude-haiku-5-5-790-control", "benefit-claude-haiku-5-5-790-final", "benefit-claude-haiku-5-5-1200-final"):
        shutil.copy(RECORDED / "benefit-claude-haiku-5-5-0.json", results / f"{name}.json")
    now = written(results)
    assert now["BenefitNoise"] == "790" and now["BLDumpTokens"] == r"13\,674"
    assert now["BLFinDumpTokens"] == "424"  # the labelled run, under its own name
