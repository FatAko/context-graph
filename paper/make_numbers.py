#!/usr/bin/env python3
"""Write numbers.tex from the result files under eval/results/.

Every number in the report comes from a measurement that is stored in the
repository. A number whose result file is missing is printed as "??", so the
report never shows a value that was not measured.

    python3 make_numbers.py && tectonic contextgraph.tex

Three generations of results are read, and each keeps its own names:

* the recorded measurements of version 1.0 (``Acc...``, ``Dev...``, ``Ctl...``, ``Scale...``,
  ``B...``, ``E...``, ``Phr...``) - the names the report has always used;
* what was recomputed beside them, never into them: counts, denominators and 95 %
  intervals from ``<run>-derived.json`` (``python -m cgeval derive``), and what the kept
  graph of a run says under the stricter definitions from ``<run>-remeasured.json``
  (``python -m cgeval measure <run>``);
* the control measurements of the final code, stored with ``--label final`` (``Fin...``,
  ``DevFin...``, ``ScaleFin...``, ``PhrFin...``, ``Chg...``, ``Doc...``, ``BSFin...``,
  ``BLFin...``, ``EFin...``, ``ELFin...``).

A proportion ``X`` that was counted comes with ``XCount``, ``XOf`` and ``XCI``.
"""

from __future__ import annotations

import json
import re
import subprocess
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RESULTS = REPO / "eval" / "results"
MISSING = "??"
MONTHS = "Januar Februar März April Mai Juni Juli August September Oktober November Dezember".split()
#: So many names of values without a measurement are printed; the rest is counted.
LISTED = 12
#: The label the control measurements of the final code are stored with.
FINAL = "final"
AGENT = "claude-haiku-5-5"
#: The larger graph of the benefit benchmark: this many statements about other components.
LARGE = 790


def load(name: str) -> dict:
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def dig(data: dict, *keys: str):
    for key in keys:
        if not isinstance(data, dict) or key not in data:
            return None
        data = data[key]
    return data


def comma(text: str) -> str:
    return text.replace(".", "{,}")


def percent(value, digits: int = 1) -> str:
    """0.984 -> 98{,}4; whole numbers lose the decimals (100, not 100,0)."""
    if value is None:
        return MISSING
    scaled = round(100 * value, digits)
    return str(int(scaled)) if float(scaled).is_integer() else comma(f"{scaled:.{digits}f}")


def number(value, digits: int = 0) -> str:
    if value is None:
        return MISSING
    if digits == 0:
        rendered = f"{round(value):,}".replace(",", r"\,")
        return rendered
    return comma(f"{value:.{digits}f}")


def interval(pair) -> str:
    if not pair:
        return MISSING
    return f"[{percent(pair[0])};\\,{percent(pair[1])}]"


def counted(macros: dict[str, str], name: str, measured: dict | None) -> None:
    """A proportion with what it was counted on: the share, its count, its denominator, its interval.

    A share that has a name already keeps the value it has: the count and the interval are
    added to it, they never replace it.
    """
    measured = measured or {}
    macros.setdefault(name, percent(measured.get("share")))
    macros[f"{name}Count"] = number(measured.get("count"))
    macros[f"{name}Of"] = number(measured.get("of"))
    macros[f"{name}CI"] = interval(measured.get("ci95"))


def collected(folder: str) -> int | None:
    """Number of tests pytest collects in a folder, asked from pytest itself."""
    try:
        output = subprocess.run(
            ["uv", "run", "pytest", folder, "--collect-only", "-q"],
            cwd=REPO / "plugin", capture_output=True, text=True, timeout=300, check=False,
        ).stdout  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None
    # With the plugin's own options pytest prints one count per file, without them one total.
    per_file = [int(count) for count in re.findall(r"^tests/\S+: (\d+)$", output, flags=re.MULTILINE)]
    total = re.search(r"^(\d+) tests? collected", output, flags=re.MULTILINE)
    return sum(per_file) if per_file else int(total[1]) if total else None


def test_count() -> str:
    """Number of the plugin's offline tests."""
    count = collected("tests")
    return MISSING if count is None else str(count)


def world(prefix: str, name: str, macros: dict[str, str]) -> None:
    pipeline, truth = load(f"{name}-pipeline"), load(f"{name}-truth")
    macros[f"{prefix}Placement"] = percent(pipeline.get("placement"))
    macros[f"{prefix}Slot"] = number(pipeline.get("slot_f1"), 3)
    macros[f"{prefix}Findings"] = percent(pipeline.get("findings_detected"))
    macros[f"{prefix}False"] = percent(pipeline.get("false_alarms"))
    macros[f"{prefix}Questions"] = percent(pipeline.get("questions"))
    macros[f"{prefix}Orders"] = percent(pipeline.get("work_orders"))
    macros[f"{prefix}Chars"] = number(pipeline.get("chars_median"))
    macros[f"{prefix}Latency"] = number(pipeline.get("latency_p95_ms"), 1)
    macros[f"{prefix}Extracted"] = percent(pipeline.get("extracted"))
    macros[f"{prefix}Node"] = percent(pipeline.get("node_correct"))
    macros[f"{prefix}Aspect"] = percent(pipeline.get("aspect_correct"))
    macros[f"{prefix}Value"] = percent(pipeline.get("value_correct"))
    macros[f"{prefix}Noise"] = percent(pipeline.get("noise_prompts_with_injection"))
    macros[f"{prefix}Cost"] = number(dig(pipeline, "llm", "cost_usd"), 2)
    macros[f"{prefix}Statements"] = number(pipeline.get("statements"))
    macros[f"{prefix}TruthQuestions"] = percent(truth.get("questions"))
    macros[f"{prefix}TruthOrders"] = percent(truth.get("work_orders"))
    macros[f"{prefix}TruthFindings"] = percent(truth.get("findings_detected"))
    macros[f"{prefix}TruthNoise"] = percent(truth.get("noise_prompts_with_injection"))
    macros[f"{prefix}TruthChars"] = number(truth.get("chars_median"))
    macros[f"{prefix}TruthLatency"] = number(truth.get("latency_p95_ms"), 1)
    macros[f"{prefix}Calls"] = number(dig(pipeline, "llm", "calls"))
    macros[f"{prefix}Duplicates"] = percent(pipeline.get("duplicates_merged"))
    macros[f"{prefix}Supersessions"] = percent(pipeline.get("supersessions_detected"))
    macros[f"{prefix}Contradictions"] = percent(pipeline.get("contradictions_detected"))


#: What is counted in a run on a world: suffix of the macro -> name of the proportion.
COUNTED = {
    "Placement": "placement",
    "PlacementAll": "placement_of_all",
    "Findings": "findings_detected",
    "Supersessions": "supersessions_detected",
    "Contradictions": "contradictions_detected",
    "False": "false_alarms",
    "Questions": "questions",
    "Orders": "work_orders",
}
#: The stricter definitions: only a graph can be measured for them, a record cannot be recounted.
COUNTED_STRICTLY = {"FindingsStrict": "findings_detected_strict", "FalseStrict": "false_alarms_strict"}


def run_on_a_world(prefix: str, stem: str, macros: dict[str, str]) -> None:
    """Counts and intervals of one run, and the stricter definitions where its graph was measured for them.

    The record itself carries them if it was measured with them. A record from before does
    not: its counts and intervals come from ``<stem>-derived.json``, the stricter
    definitions from ``<stem>-remeasured.json`` if the kept graph was measured again.
    """
    recorded, derived, again = load(stem), load(f"{stem}-derived"), load(f"{stem}-remeasured")
    own = recorded.get("proportions") or {}
    strictly = recorded if own else again
    for suffix, name in COUNTED.items():
        counted(macros, f"{prefix}{suffix}", (own or dig(derived, "proportions") or {}).get(name))
    for suffix, name in COUNTED_STRICTLY.items():
        counted(macros, f"{prefix}{suffix}", dig(strictly, "proportions", name))
    macros[f"{prefix}OrdersCIByOrder"] = interval(dig(strictly, "proportions", "work_orders", "ci95_by_order"))
    macros[f"{prefix}SupersessionsDirect"] = number(strictly.get("supersessions_replaced_directly"))
    # What a record alone allows: a floor for the strict count of false alarms.
    floor = None if own else derived.get("false_alarms_strict_at_least")
    macros[f"{prefix}FalseStrictAtLeast"] = percent(dig(floor or {}, "share"))
    macros[f"{prefix}FalseStrictAtLeastCount"] = number(dig(floor or {}, "count"))
    checks = strictly.get("checks") or {}
    macros[f"{prefix}ChecksShortConflicts"] = number(dig(checks, "open_conflicts_with_fewer_than_two_active", "count"))
    macros[f"{prefix}ChecksAcrossSlots"] = number(dig(checks, "replacements_across_slots", "count"))


def control(prefix: str, stem: str, macros: dict[str, str]) -> None:
    """A control run: the headline measures of a run that is not the acceptance measurement."""
    result = load(stem)
    macros[f"{prefix}Placement"] = percent(result.get("placement"))
    macros[f"{prefix}Slot"] = number(result.get("slot_f1"), 3)
    macros[f"{prefix}Findings"] = percent(result.get("findings_detected"))
    macros[f"{prefix}False"] = percent(result.get("false_alarms"))
    macros[f"{prefix}Questions"] = percent(result.get("questions"))
    macros[f"{prefix}Orders"] = percent(result.get("work_orders"))
    macros[f"{prefix}Chars"] = number(result.get("chars_median"))
    macros[f"{prefix}Noise"] = percent(result.get("noise_prompts_with_injection"), 0)


def raw(value) -> str:
    """A percentage with a decimal point, for drawing: 0.984 -> 98.4 (0 if not measured)."""
    return "0" if value is None else f"{100 * value:.1f}"


CONDITIONS = (("none", "None"), ("dump", "Dump"), ("graph", "Graph"), ("oracle", "Oracle"))
ARMS = (("without plugin", "Off"), ("with plugin", "On"))


def benefit(prefix: str, name: str, macros: dict[str, str], conditions=CONDITIONS) -> dict:
    data = load(name)
    for condition, label in conditions:
        row = dig(data, "summary", condition) or {}
        macros[f"{prefix}{label}"] = percent(row.get("compliance"))
        macros[f"{prefix}{label}Raw"] = raw(row.get("compliance"))
        macros[f"{prefix}{label}CI"] = interval(row.get("ci95"))
        macros[f"{prefix}{label}All"] = percent(row.get("all_rules_met"), 0)
        if "context_tokens_estimate" in row or not row:
            macros[f"{prefix}{label}Tokens"] = number(row.get("context_tokens_estimate"))
    return data


def largest_benefit() -> str:
    """The recorded benefit run with the most unrelated statements (not a control or a labelled run)."""
    sizes = [int(match[1]) for path in RESULTS.glob(f"benefit-{AGENT}-*.json") if (match := re.fullmatch(rf"benefit-{AGENT}-(\d+)", path.stem))]
    return f"benefit-{AGENT}-{max(sizes)}" if sizes and max(sizes) else "-"


def sessions(prefix: str, name: str, macros: dict[str, str]) -> None:
    """Real sessions with and without the plugin."""
    real = benefit(prefix, name, macros, ARMS)
    prompts, injected = dig(real, "service_counters", "prompts"), dig(real, "service_counters", "statements_injected")
    macros[f"{prefix}Tasks"] = number(real.get("tasks"))
    macros[f"{prefix}Prompts"] = number(prompts)
    macros[f"{prefix}Injected"] = number(injected)
    macros[f"{prefix}InjectedMean"] = number(injected / prompts, 1) if prompts else MISSING
    macros[f"{prefix}GraphStatements"] = number(dig(real, "graph_counts", "statements_active"))


def phrasing_first(macros: dict[str, str]) -> None:
    """The first phrasing measurements: the activity estimate alone, both halves, before and after the change."""
    phrasing = load("phrasing")
    for label, prefix in (("before", "PhrBefore"), ("after", "PhrAfter")):
        for split, suffix in (("dev", "Dev"), ("test", "Test")):
            row = dig(phrasing, label, split) or {}
            macros[f"{prefix}{suffix}"] = percent(row.get("rules_where_needed"))
            macros[f"{prefix}{suffix}False"] = percent(row.get("rules_where_not_needed"))
            macros[f"{prefix}{suffix}German"] = percent(row.get("rules_where_needed_de"))
            macros[f"{prefix}{suffix}English"] = percent(row.get("rules_where_needed_en"))
    dev_n, test_n = dig(phrasing, "after", "dev", "prompts"), dig(phrasing, "after", "test", "prompts")
    macros["PhrDevN"], macros["PhrTestN"] = number(dev_n), number(test_n)
    macros["PhrTotal"] = number(dev_n + test_n) if dev_n and test_n else MISSING
    needing = sum(dig(phrasing, "after", "test", kind, "prompts") or 0 for kind in ("work", "howto"))
    macros["PhrTestNeeding"] = number(needing or None)
    macros["PhrTestOthers"] = number(test_n - needing if test_n and needing else None)
    # The same numbers per kind of prompt, counted (python -m cgeval derive).
    derived = load("phrasing-derived")
    macros["PhrHeldOutEvaluations"] = number(derived.get("held_out_evaluations_recorded"))
    for split, suffix in (("dev", "Dev"), ("test", "Test")):
        half = dig(derived, "after", split) or {}
        counted(macros, f"PhrAfter{suffix}Needing", half.get("needing_rules_right"))
        counted(macros, f"PhrAfter{suffix}ChatOfftopic", half.get("chat_and_offtopic_with_rules"))
        counted(macros, f"PhrAfter{suffix}Fact", half.get("fact_with_rules"))


def phrasing_read(prefix: str, name: str, macros: dict[str, str]) -> None:
    """Phrasings measured through the read path, beside the estimate alone."""
    result = load(name)
    macros[f"{prefix}Evaluation"] = number(result.get("held_out_evaluation"))
    for half, suffix in (("dev", "Dev"), ("held_out", "Test")):
        macros[f"{prefix}{suffix}N"] = number(dig(result, half, "prompts"))
        for view, mark in (("read_path", ""), ("estimate_alone", "Estimate")):
            row = dig(result, half, view) or {}
            counted(macros, f"{prefix}{suffix}{mark}Needing", row.get("needing_rules_right"))
            counted(macros, f"{prefix}{suffix}{mark}ChatOfftopic", row.get("chat_and_offtopic_with_rules"))
            counted(macros, f"{prefix}{suffix}{mark}Fact", row.get("fact_with_rules"))


def changes(prefix: str, name: str, macros: dict[str, str]) -> None:
    """Changes of mind without cue words."""
    result = load(name)
    macros[f"{prefix}Evaluation"] = number(result.get("held_out_evaluation"))
    for half, suffix in (("dev", "Dev"), ("held_out", "Test")):
        for kind, measure, mark in (
            ("change", "applied", "Applied"),
            ("change", "asked_instead", "Asked"),
            ("change", "lost", "Lost"),
            ("doubt", "replaced_silently", "DoubtReplaced"),
            ("aside", "value_lost", "AsideLost"),
            ("aside", "conflict_opened", "AsideConflict"),
        ):
            counted(macros, f"{prefix}{suffix}{mark}", dig(result, half, kind, measure))


def documents(prefix: str, name: str, macros: dict[str, str]) -> None:
    """The document layer on notes made of a world's utterances."""
    result = load(name)
    for variant, mark in (("assigned to their node", "Assigned"), ("assigned to nothing", "Loose")):
        row = result.get(variant) or {}
        macros[f"{prefix}{mark}Documents"] = number(row.get("documents"))
        macros[f"{prefix}{mark}Sections"] = number(row.get("sections"))
        counted(macros, f"{prefix}{mark}Document", row.get("answer_document_offered"))
        counted(macros, f"{prefix}{mark}Offered", row.get("answer_section_offered"))
        counted(macros, f"{prefix}{mark}First", row.get("answer_section_offered_first"))
        counted(macros, f"{prefix}{mark}Noise", row.get("noise_prompts_offered_a_section"))


def origins(prefix: str, scale: dict, macros: dict[str, str]) -> None:
    by_origin = scale.get("conflicts_by_origin") or {}
    for mark, start in (("Slot", "slot check"), ("Checker", "checker")):
        macros[f"{prefix}{mark}"] = number(sum(n for origin, n in by_origin.items() if origin.startswith(start)) if by_origin else None)


def scale_first(macros: dict[str, str]) -> None:
    """The recorded scale run."""
    scale = load("scale")
    outcomes = scale.get("agent_outcomes") or {}
    written = sum(count for outcome, count in outcomes.items() if outcome not in ("refused", "error")) or None
    macros["ScaleStatements"] = number(scale.get("statements_total"))
    macros["ScaleAgentStatements"] = number(written)
    macros["ScalePrompts"] = number(scale.get("read_prompts"))
    macros["ScaleReadPfifty"] = number(scale.get("read_ms_p50"), 1)
    macros["ScaleReadPninetyfive"] = number(scale.get("read_ms_p95"), 1)
    macros["ScaleReadMax"] = number(scale.get("read_ms_max"), 1)
    macros["ScaleWritePfifty"] = number(scale.get("write_ms_p50"), 0)
    macros["ScaleUnassigned"] = percent(scale.get("unassigned_share"))
    macros["ScaleConflicts"] = number(scale.get("conflicts_per_1000_agent_statements"), 1)
    macros["ScaleNodes"] = number(dig(scale, "counts", "nodes"))
    macros["ScaleWritePninetyfive"] = number(scale.get("write_ms_p95"), 0)
    macros["ScaleConflictsOpen"] = number(dig(scale, "counts", "conflicts_open"))
    macros["ScaleContested"] = number(scale.get("statements_in_conflicts"))
    macros["ScaleLargest"] = number(scale.get("largest_conflict"))
    origins("ScaleConflicts", scale, macros)  # as recorded: read from a journal that had forgotten its beginning
    macros["ScaleMerged"] = number(dig(scale, "counts", "statements_merged"))
    macros["ScaleCalls"] = number((dig(scale, "llm", "calls") or 0) + (dig(scale, "llm", "cache_hits") or 0) if scale else None)


def scale_measured(prefix: str, name: str, macros: dict[str, str]) -> None:
    """A scale graph measured with what was added later: where conflicts really come from,
    the checks, what can be parked, and what a prompt waits for."""
    scale = load(name)
    outcomes = scale.get("agent_outcomes") or {}
    macros[f"{prefix}Statements"] = number(scale.get("statements_total"))
    macros[f"{prefix}AgentStatements"] = number(sum(count for outcome, count in outcomes.items() if outcome not in ("refused", "error")) or None)
    macros[f"{prefix}Nodes"] = number(dig(scale, "counts", "nodes"))
    macros[f"{prefix}ReadPfifty"] = number(scale.get("read_ms_p50"), 1)
    macros[f"{prefix}ReadPninetyfive"] = number(scale.get("read_ms_p95"), 1)
    macros[f"{prefix}ReadFormattedPninetyfive"] = number(scale.get("read_formatted_ms_p95"), 1)
    for key, mark in (("hook_ms", "Hook"), ("hook_unbound_ms", "HookUnbound"), ("http_ms", "Http"), ("interpreter_ms", "Interpreter")):
        macros[f"{prefix}{mark}Pfifty"] = number(dig(scale, "hook", key, "p50"), 0)
        macros[f"{prefix}{mark}Pninetyfive"] = number(dig(scale, "hook", key, "p95"), 0)
    macros[f"{prefix}Conflicts"] = number(scale.get("conflicts_per_1000_agent_statements"), 1)
    macros[f"{prefix}ConflictsOpen"] = number(dig(scale, "counts", "conflicts_open"))
    origins(f"{prefix}Conflicts", scale, macros)
    macros[f"{prefix}Contested"] = number(scale.get("statements_in_conflicts"))
    macros[f"{prefix}Largest"] = number(scale.get("largest_conflict"))
    macros[f"{prefix}ChecksShortConflicts"] = number(dig(scale, "checks", "open_conflicts_with_fewer_than_two_active", "count"))
    macros[f"{prefix}ChecksAcrossSlots"] = number(dig(scale, "checks", "replacements_across_slots", "count"))
    macros[f"{prefix}Unassigned"] = percent(scale.get("unassigned_share"))
    macros[f"{prefix}UnassignedTypes"] = ", ".join(scale.get("unassigned_possible_for") or []) or ("--" if scale else MISSING)
    counted(macros, f"{prefix}UnassignedAmong", scale.get("unassigned_among_those_types"))


def main() -> None:
    today = date.today()
    macros: dict[str, str] = {"Stand": f"{today.day}. {MONTHS[today.month - 1]} {today.year}", "NTests": test_count()}
    macros["NTestsEval"] = number(collected("../eval/tests"))

    # --- the recorded measurements of version 1.0 --------------------------------------------
    world("Dev", "dev", macros)
    world("Acc", "acceptance", macros)

    small = benefit("BS", f"benefit-{AGENT}-0", macros)
    large = benefit("BL", largest_benefit(), macros)
    macros["BenefitTasks"] = number(small.get("tasks") or large.get("tasks"))
    macros["BenefitNoise"] = number(large.get("scale"))
    macros["BenefitGraphStatements"] = number(dig(large, "graph_counts", "statements_active"))
    dump_tokens = dig(large, "summary", "dump", "context_tokens_estimate")
    graph_tokens = dig(large, "summary", "graph", "context_tokens_estimate")
    macros["BLTokenRatio"] = number(dump_tokens / graph_tokens) if dump_tokens and graph_tokens else MISSING
    macros["BLTokenShare"] = percent(graph_tokens / dump_tokens) if dump_tokens and graph_tokens else MISSING

    sessions("E", f"e2e-{AGENT}", macros)
    second = benefit("ES", "e2e-claude-sonnet-5-5", macros, ARMS)
    macros["ESTasks"] = number(second.get("tasks"))

    phrasing_first(macros)

    # Control runs of the final code of 1.0; the frozen measurements above stay the official ones.
    control("Ctl", "acceptance-control", macros)
    control("DevCtl", "dev-control", macros)

    scale_first(macros)

    # --- recomputed beside the recorded measurements -----------------------------------------
    run_on_a_world("Acc", "acceptance-pipeline", macros)
    run_on_a_world("Dev", "dev-pipeline", macros)
    run_on_a_world("Ctl", "acceptance-control", macros)
    run_on_a_world("DevCtl", "dev-control", macros)
    scale_measured("ScaleAgain", "scale-remeasured", macros)

    # --- the control measurements of the final code ------------------------------------------
    control("Fin", f"acceptance-pipeline-{FINAL}", macros)
    control("DevFin", f"dev-pipeline-{FINAL}", macros)
    run_on_a_world("Fin", f"acceptance-pipeline-{FINAL}", macros)
    run_on_a_world("DevFin", f"dev-pipeline-{FINAL}", macros)
    scale_measured("ScaleFin", f"scale-{FINAL}", macros)
    phrasing_read("PhrFin", f"phrasing-{FINAL}", macros)
    changes("Chg", f"changes-{FINAL}", macros)
    documents("DevDoc", f"dev-documents-{FINAL}", macros)
    documents("AccDoc", f"acceptance-documents-{FINAL}", macros)
    benefit("BSFin", f"benefit-{AGENT}-0-{FINAL}", macros)
    benefit("BLFin", f"benefit-{AGENT}-{LARGE}-{FINAL}", macros)
    sessions("EFin", f"e2e-{AGENT}-{FINAL}", macros)
    sessions("ELFin", f"e2e-{AGENT}-{LARGE}-{FINAL}", macros)

    lines = ["% Generated by make_numbers.py from eval/results/ - do not edit."]
    lines += [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in sorted(macros.items())]
    (HERE / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    missing = sorted(name for name, value in macros.items() if MISSING in value)
    listed = ", ".join(missing[:LISTED]) + (f" and {len(missing) - LISTED} more" if len(missing) > LISTED else "")
    print(f"numbers.tex: {len(macros)} values" + (f", {len(missing)} of them not measured ({MISSING}): {listed}" if missing else ""))


if __name__ == "__main__":
    main()
