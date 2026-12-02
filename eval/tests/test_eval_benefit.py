"""The benefit benchmark: its machine checks, which rules apply where, and its summaries."""

from __future__ import annotations

import json
import os
import sys

import pytest
import yaml
from cgeval import benefit, e2e, live
from where import RECORDED

GOOD = '''# SPDX-License-Identifier: MIT
import logging


class AppError(Exception):
    pass


def parse_duration(text: str) -> int:
  if not text:
    raise AppError("empty")
  logging.info("parsed")
  return 1
'''


# --- the checks ----------------------------------------------------------------------------


def test_indentation_is_read_from_the_tokens():
    assert benefit.indentation("2 spaces")(GOOD)
    assert not benefit.indentation("4 spaces")(GOOD)
    assert benefit.indentation("tabs")(GOOD.replace("    ", "\t\t").replace("  ", "\t"))
    assert not benefit.indentation("2 spaces")("x = 1\n")  # nothing is indented: nothing shows the rule


def test_function_names_ignore_dunders_and_test_functions():
    assert benefit.function_names("snake_case")(GOOD)
    assert not benefit.function_names("camelCase")(GOOD)
    assert benefit.function_names("camelCase")("def parseLine(x):\n    return x\n\ndef __repr__(self):\n    return ''\n")


def test_header_imports_print_types_and_line_length():
    assert benefit.header(GOOD) and not benefit.header("import os\n" + GOOD)
    assert benefit.no_import("requests")(GOOD) and not benefit.no_import("logging")(GOOD)
    assert not benefit.no_import("re")("from re import compile\n")
    assert benefit.no_print(GOOD) and not benefit.no_print("print('x')\n")
    assert benefit.typed(GOOD) and not benefit.typed("def f(x):\n    return x\n")
    assert benefit.no_main_block(GOOD) and not benefit.no_main_block('if __name__ == "__main__":\n    pass\n')
    assert benefit.line_length(79)(GOOD) and not benefit.line_length(20)(GOOD)


def test_error_rules():
    assert benefit.raises_app_error(GOOD)
    assert not benefit.raises_app_error(GOOD.replace('raise AppError("empty")', 'raise ValueError("empty")'))
    assert not benefit.never_raises(GOOD) and benefit.never_raises("def f() -> None:\n    return None\n")


def test_test_rules():
    unittest_file = "import unittest\n\nclass T(unittest.TestCase):\n    def test_should_work(self):\n        pass\n"
    pytest_file = "def test_works():\n    assert True\n"
    assert benefit.uses_unittest(unittest_file) and not benefit.uses_unittest(pytest_file)
    assert benefit.uses_pytest(pytest_file) and not benefit.uses_pytest(unittest_file)
    assert benefit.test_names(unittest_file) and not benefit.test_names(pytest_file)


def test_code_that_does_not_parse_meets_no_rule_that_needs_parsing():
    broken = "def f(:\n"
    assert not benefit.no_print(broken) and not benefit.no_import("re")(broken) and not benefit.typed(broken)
    assert benefit.extract_code("Here you go:\n```python\nx = 1\n```\nDone.") == "x = 1\n"
    assert benefit.extract_code("x = 1") == "x = 1\n"


# --- which rules apply ---------------------------------------------------------------------


def _keys(node: str, activity: str) -> set[str]:
    return {rule.key for rule in benefit.applicable(node, activity)}


def test_the_nearest_rule_of_a_slot_applies_and_a_changed_rule_is_gone():
    project = _keys("", "code")
    assert "indent2" in project and "indent4" not in project  # explicitly changed
    assert len(project) == 9
    importer = _keys("Importer", "code")
    assert {"imp-tabs", "imp-camel", "imp-no-re"} <= importer and "indent2" not in importer and "snake" not in importer
    parser = _keys("CSV Parser", "code")
    assert {"csv-snake", "csv-no-csv", "imp-tabs", "imp-no-re"} <= parser and "imp-camel" not in parser
    billing = _keys("Billing API", "code")
    assert {"bill-len", "bill-none"} <= billing and "len79" not in billing and "app-error" not in billing


def test_tests_are_code_but_have_no_functions_of_their_own_style():
    assert _keys("", "test") == {"indent2", "header", "no-requests", "no-print", "no-main", "len79", "unittest", "test-names"}
    assert "bill-pytest" in _keys("Billing API", "test") and "unittest" not in _keys("Billing API", "test")


def test_there_are_48_tasks_and_454_single_checks():
    tasks = benefit.tasks()
    assert len(tasks) == 48 and len({task.key for task in tasks}) == 48
    assert sum(len(task.rules) for task in tasks) == 454
    assert len(benefit.RULES) == 20


def test_unrelated_statements_are_the_same_for_the_same_count():
    assert benefit.distractors(30) == benefit.distractors(30)
    assert len(benefit.distractors(790)) == 790


# --- the summaries -------------------------------------------------------------------------


def test_a_summary_counts_rules_and_tasks():
    rows = [
        {"task": "a", "condition": "graph", "context_chars": 400, "checks": {"x": True, "y": True}, "cached": False},
        {"task": "b", "condition": "graph", "context_chars": 800, "checks": {"x": True, "y": False}, "cached": True},
        {"task": "a", "condition": "none", "context_chars": 0, "checks": {"x": False, "y": False}},
    ]
    summary = benefit.summarize(rows)
    assert list(summary) == ["graph", "none"]
    graph = summary["graph"]
    assert graph["compliance"] == pytest.approx(3 / 4)
    assert graph["all_rules_met"] == pytest.approx(1 / 2)
    assert graph["context_chars_mean"] == 600 and graph["context_tokens_estimate"] == 150
    assert graph["by_rule"] == {"x": 1.0, "y": 0.5}
    assert graph["answers_from_cache"] == 1
    assert graph["ci95"][0] <= graph["compliance"] <= graph["ci95"][1]
    assert summary["none"]["compliance"] == 0.0 and "answers_from_cache" not in summary["none"]


@pytest.mark.parametrize("name", ["benefit-claude-haiku-5-5-0", "benefit-claude-haiku-5-5-790", "e2e-claude-haiku-5-5", "e2e-claude-sonnet-5-5"])
def test_the_recorded_summaries_follow_from_the_recorded_rows(name):
    # The rows are in the record. Summarizing them again must give what was reported, interval included.
    recorded = json.loads((RECORDED / f"{name}.json").read_text(encoding="utf-8"))
    again = benefit.summarize(recorded["rows"])
    for condition, row in recorded["summary"].items():
        for key, value in row.items():
            assert again[condition][key] == pytest.approx(value), (condition, key)


# --- real sessions -------------------------------------------------------------------------


def test_every_task_is_the_default_and_a_subset_is_balanced():
    assert len(e2e.chosen_tasks(48)) == 48 == len(benefit.tasks())
    twelve = e2e.chosen_tasks(12)
    places = {(task.node, task.activity) for task in benefit.tasks()}
    assert {(task.node, task.activity) for task in twelve} == places
    assert all(sum((task.node, task.activity) == place for task in twelve) == 2 for place in places)


def test_a_session_runs_without_tools_and_only_one_arm_loads_the_plugin():
    without, with_plugin = e2e.session_command("m", False), e2e.session_command("m", True)
    assert without[without.index("--tools") + 1] == ""
    assert "-p" in without and "--plugin-dir" not in without
    assert with_plugin[with_plugin.index("--plugin-dir") + 1] == str(live.PLUGIN)
    assert without[without.index("--model") + 1] == "m"


def test_the_result_says_how_the_sessions_ran():
    small, large = e2e.how_the_sessions_ran(0), e2e.how_the_sessions_ran(790)
    assert small["tools"] == "all switched off" and "one prompt" in small["session"]
    assert small["graph"] == "the team's 20 rules and nothing else"
    assert large["graph"] == "the team's 20 rules and 790 statements about other components"
    assert "not a notes file" in small["without_plugin"] and "named in the prompt of both arms" in small["place_of_work"]
    assert small["flags"][small["flags"].index("--tools") + 1] == '""'


def test_a_session_of_the_evaluation_is_cut_off_from_this_process(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CG_INTERNAL", "1")
    monkeypatch.setenv("CG_LLM_CACHE", "/the/answers/of/the/evaluation")
    env = live.environment(tmp_path / "home", 7475)
    assert "CLAUDECODE" not in env and "CG_INTERNAL" not in env and "VIRTUAL_ENV" not in env
    assert env["CG_HOME"] == str(tmp_path / "home") and env["CG_PORT"] == "7475"
    assert env["CG_LLM_CACHE"] == str(tmp_path / "home" / "cache" / "llm")
    # Hooks of a session run under the machine's python3, not under the evaluation's environment.
    assert os.path.join(sys.prefix, "bin") not in env["PATH"].split(os.pathsep)


def test_capture_is_switched_off_in_the_settings(tmp_path):
    folder = tmp_path / "graphs" / "atlas"
    folder.mkdir(parents=True)
    (folder / "settings.yaml").write_text("# settings\nversion: 1\ncapture: true   # extract\ninjection:\n  max_statements: 24\n", encoding="utf-8")
    live.stop_capturing(tmp_path, "atlas")
    assert yaml.safe_load((folder / "settings.yaml").read_text(encoding="utf-8")) == {"version": 1, "capture": False, "injection": {"max_statements": 24}}
