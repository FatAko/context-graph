#!/usr/bin/env python3
"""Write numbers.tex from the result files under eval/results/.

Every number in the report comes from a measurement that is stored in the
repository. A number whose result file is missing is printed as "??", so the
report never shows a value that was not measured.

    python3 make_numbers.py && tectonic contextgraph.tex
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


def test_count() -> str:
    """Number of collected tests, asked from pytest itself."""
    try:
        output = subprocess.run(
            ["uv", "run", "pytest", "--collect-only", "-q"],
            cwd=REPO / "plugin", capture_output=True, text=True, timeout=300, check=False,
        ).stdout  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return MISSING
    per_file = [int(count) for count in re.findall(r"^tests/\S+: (\d+)$", output, flags=re.MULTILINE)]
    return str(sum(per_file)) if per_file else MISSING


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


def main() -> None:
    today = date.today()
    macros: dict[str, str] = {"Stand": f"{today.day}. {MONTHS[today.month - 1]} {today.year}", "NTests": test_count()}
    world("Dev", "dev", macros)
    world("Acc", "acceptance", macros)

    small = benefit("BS", "benefit-claude-haiku-5-5-0", macros)
    large_name = next(
        (path.stem for path in sorted(RESULTS.glob("benefit-claude-haiku-5-5-*.json"), key=lambda p: -int(p.stem.rsplit("-", 1)[1]))),
        "",
    )
    large = benefit("BL", large_name, macros) if large_name and not large_name.endswith("-0") else benefit("BL", "-", macros)
    macros["BenefitTasks"] = number(small.get("tasks") or large.get("tasks"))
    macros["BenefitNoise"] = number(large.get("scale"))
    macros["BenefitGraphStatements"] = number(dig(large, "graph_counts", "statements_active"))
    dump_tokens = dig(large, "summary", "dump", "context_tokens_estimate")
    graph_tokens = dig(large, "summary", "graph", "context_tokens_estimate")
    macros["BLTokenRatio"] = number(dump_tokens / graph_tokens) if dump_tokens and graph_tokens else MISSING
    macros["BLTokenShare"] = percent(graph_tokens / dump_tokens) if dump_tokens and graph_tokens else MISSING

    real = benefit("E", "e2e-claude-haiku-5-5", macros, ARMS)
    macros["ETasks"] = number(real.get("tasks"))
    macros["EPrompts"] = number(dig(real, "service_counters", "prompts"))
    macros["EInjected"] = number(dig(real, "service_counters", "statements_injected"))
    prompts, injected = dig(real, "service_counters", "prompts"), dig(real, "service_counters", "statements_injected")
    macros["EInjectedMean"] = number(injected / prompts, 1) if prompts else MISSING
    second = benefit("ES", "e2e-claude-sonnet-5-5", macros, ARMS)
    macros["ESTasks"] = number(second.get("tasks"))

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

    # Control runs of the final code; the frozen measurements above stay the official ones.
    for prefix, name in (("Ctl", "acceptance-control"), ("DevCtl", "dev-control")):
        control = load(name)
        macros[f"{prefix}Placement"] = percent(control.get("placement"))
        macros[f"{prefix}Slot"] = number(control.get("slot_f1"), 3)
        macros[f"{prefix}Findings"] = percent(control.get("findings_detected"))
        macros[f"{prefix}False"] = percent(control.get("false_alarms"))
        macros[f"{prefix}Questions"] = percent(control.get("questions"))
        macros[f"{prefix}Orders"] = percent(control.get("work_orders"))
        macros[f"{prefix}Chars"] = number(control.get("chars_median"))
        macros[f"{prefix}Noise"] = percent(control.get("noise_prompts_with_injection"), 0)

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
    origins = scale.get("conflicts_by_origin") or {}
    macros["ScaleConflictsSlot"] = number(sum(n for origin, n in origins.items() if origin.startswith("slot check")) if origins else None)
    macros["ScaleConflictsChecker"] = number(sum(n for origin, n in origins.items() if origin.startswith("checker")) if origins else None)
    macros["ScaleMerged"] = number(dig(scale, "counts", "statements_merged"))
    macros["ScaleCalls"] = number((dig(scale, "llm", "calls") or 0) + (dig(scale, "llm", "cache_hits") or 0) if scale else None)

    lines = ["% Generated by make_numbers.py from eval/results/ - do not edit."]
    lines += [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in sorted(macros.items())]
    (HERE / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    missing = sorted(name for name, value in macros.items() if MISSING in value)
    print(f"numbers.tex: {len(macros)} values" + (f", missing: {', '.join(missing)}" if missing else ""))


if __name__ == "__main__":
    main()
