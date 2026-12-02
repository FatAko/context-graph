"""What recorded results allow: counts, denominators and intervals beside the record, never in it."""

from __future__ import annotations

import json
import shutil

import pytest
from cgeval import __main__ as cli
from cgeval import derive
from cgeval.stats import wilson
from cgeval.world import World
from where import RECORDED, WORLDS


@pytest.fixture
def recorded(records):
    """A copy of the repository's recorded results, as they were first recorded."""
    for path in RECORDED.glob("*.json"):
        if not path.stem.endswith(("-derived", "-remeasured")):
            shutil.copy(path, records / path.name)
    return records


def _derived(stem: str) -> dict:
    return derive.derive(stem, RECORDED, WORLDS)


def test_the_acceptance_run_counted():
    derived = _derived("acceptance-pipeline")
    counted = derived["proportions"]
    assert derived["derived_from"]["file"] == "acceptance-pipeline.json" and len(derived["derived_from"]["sha256"]) == 64
    assert (counted["findings_detected"]["count"], counted["findings_detected"]["of"]) == (31, 34)
    assert counted["findings_detected"]["ci95"] == list(wilson(31, 34))
    assert (counted["contradictions_detected"]["count"], counted["contradictions_detected"]["of"]) == (13, 16)
    assert (counted["supersessions_detected"]["count"], counted["supersessions_detected"]["of"]) == (18, 18)
    assert (counted["duplicates_merged"]["count"], counted["duplicates_merged"]["of"]) == (20, 22)
    assert (counted["false_alarms"]["count"], counted["false_alarms"]["of"]) == (4, 36)
    assert (counted["placement"]["count"], counted["placement"]["of"]) == (45, 45)
    assert (counted["placement_of_all"]["count"], counted["placement_of_all"]["of"]) == (45, 46)
    assert (counted["questions"]["count"], counted["questions"]["of"]) == (60, 60)
    assert (counted["work_orders"]["count"], counted["work_orders"]["of"]) == (259, 284)
    assert (counted["noise_prompts_with_injection"]["count"], counted["noise_prompts_with_injection"]["of"]) == (1, 20)
    assert (counted["extracted"]["count"], counted["extracted"]["of"]) == (258, 259)


def test_a_record_allows_only_a_floor_for_the_strict_count_of_false_alarms():
    # 36 flagged pairs; at most 13 contradictions in a conflict and 18 planted changes can have been
    # flagged rightly. Which statement replaced which is not in the record: 5 is the floor, not the count.
    floor = _derived("acceptance-pipeline")["false_alarms_strict_at_least"]
    assert (floor["count"], floor["of"]) == (5, 36) and "at least" in floor["why"]
    # A run without any wrong flag on a planted pair is not accused of one.
    assert _derived("dev-truth")["false_alarms_strict_at_least"]["count"] == 0
    assert _derived("acceptance-control")["false_alarms_strict_at_least"]["count"] == 5


def test_the_floor_is_never_below_the_count_the_record_states():
    recorded = json.loads((RECORDED / "dev-truth.json").read_text(encoding="utf-8")) | {"flagged": 40, "false": 9}
    floor = derive.world_result(recorded, World.load(WORLDS / "dev.json"))["false_alarms_strict_at_least"]
    assert floor["count"] == 9


def test_a_share_that_is_no_share_of_the_world_is_refused():
    recorded = json.loads((RECORDED / "dev-truth.json").read_text(encoding="utf-8")) | {"questions": 0.955}
    with pytest.raises(ValueError, match=r"questions: 0\.955 is not a share of 60 cases"):
        derive.world_result(recorded, World.load(WORLDS / "dev.json"))


def test_the_first_phrasing_measurements_per_kind_of_prompt():
    derived = _derived("phrasing")
    assert derived["held_out_evaluations_recorded"] == 2
    assert "no rule was injected" in derived["what"]
    held_out = derived["after"]["test"]
    assert (held_out["needing_rules_right"]["count"], held_out["needing_rules_right"]["of"]) == (35, 36)
    assert (held_out["chat_and_offtopic_with_rules"]["count"], held_out["chat_and_offtopic_with_rules"]["of"]) == (4, 7)
    assert (held_out["fact_with_rules"]["count"], held_out["fact_with_rules"]["of"]) == (0, 13)
    assert (held_out["others_with_rules"]["count"], held_out["others_with_rules"]["of"]) == (4, 20)
    assert held_out["others_with_rules"]["share"] == pytest.approx(0.2)  # the number that was reported
    dev = derived["after"]["dev"]
    assert (dev["needing_rules_right"]["count"], dev["chat_and_offtopic_with_rules"]["count"], dev["chat_and_offtopic_with_rules"]["of"]) == (44, 3, 11)


def test_what_is_derived_by_default_is_what_was_recorded_without_counts(recorded):
    assert derive.derivable(recorded) == [
        "acceptance-control", "acceptance-pipeline", "acceptance-truth", "dev-control", "dev-pipeline", "dev-truth", "phrasing",
    ]  # fmt: skip


def test_deriving_leaves_the_records_alone_and_is_kept_itself(recorded, monkeypatch, capsys):
    monkeypatch.setattr(cli, "worlds_dir", lambda: WORLDS)
    before = {path.name: path.read_bytes() for path in recorded.iterdir()}
    assert cli.main(["derive"]) == 0
    assert all((recorded / name).read_bytes() == content for name, content in before.items())
    written = sorted(path.name for path in recorded.iterdir() if path.name not in before)
    assert written == [f"{stem}-derived.json" for stem in derive.derivable(recorded)]
    assert cli.main(["derive", "phrasing"]) == 0
    assert "phrasing-derived.json: up to date" in capsys.readouterr().out
    # A derivation that is there and says something else is not written over.
    path = recorded / "phrasing-derived.json"
    path.write_text(json.dumps({"derived_from": "something else"}), encoding="utf-8")
    assert cli.main(["derive", "phrasing"]) == 1
    assert json.loads(path.read_text(encoding="utf-8")) == {"derived_from": "something else"}
    assert derive.derivable(recorded) == [stem for stem in derive.derivable(recorded) if not stem.endswith("-derived")]


def test_the_derivations_in_the_repository_are_those_of_its_records():
    # Whoever changes a record or the derivation has to derive again - and will see what changed.
    for stem in derive.derivable(RECORDED):
        path = RECORDED / f"{stem}-derived.json"
        assert path.is_file(), f"{path.name} is missing: python -m cgeval derive"
        assert json.loads(path.read_text(encoding="utf-8")) == json.loads(json.dumps(_derived(stem))), path.name
