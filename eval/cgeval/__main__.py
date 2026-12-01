"""Command line of the evaluation.

    python -m cgeval world NAME        generate and formulate a world (stronger model), store it under eval/worlds/
    python -m cgeval truth NAME        build the graph from structured truth (no model) and measure
    python -m cgeval pipeline NAME     build the graph through the real write path (extraction model) and measure
    python -m cgeval measure NAME      measure an existing pipeline graph again
    python -m cgeval benefit [SCALE] [MODEL]   agent benefit benchmark; SCALE = number of unrelated statements
    python -m cgeval scale [AGENT] [TOTAL]     scale test: AGENT statements by parallel agents, filled up to TOTAL
    python -m cgeval e2e [TASKS] [MODEL]       real Claude Code sessions with and without the plugin
    python -m cgeval phrasing [LABEL] [failures]  natural phrasings: is a prompt seen for what it is about to do?

Run from the plugin folder: ``PYTHONPATH=../eval uv run python -m cgeval ...``.
Model answers are cached under eval/.cache, so repeating a step costs nothing.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

EVAL = Path(__file__).resolve().parent.parent
WORLDS_DIR = EVAL / "worlds"
RESULTS_DIR = EVAL / "results"
WORK_DIR = EVAL / ".work"
os.environ.setdefault("CG_LLM_CACHE", str(EVAL / ".cache" / "llm"))
# The embedding model is shared with an installed plugin if there is one; nothing else of its home is touched.
_INSTALLED_MODELS = Path.home() / ".contextgraph" / "models"
os.environ.setdefault(
    "CG_MODEL_CACHE", str(_INSTALLED_MODELS if _INSTALLED_MODELS.is_dir() else Path.home() / ".cache" / "contextgraph" / "models")
)

from contextgraph.llm import Llm  # noqa: E402

from . import measure as measures  # noqa: E402
from .formulate import formulate  # noqa: E402
from .pipeline import Run, open_run, run_pipeline, run_truth  # noqa: E402
from .world import WORLDS, World, generate  # noqa: E402


def load_world(name: str) -> World:
    path = WORLDS_DIR / f"{name}.json"
    if not path.is_file():
        sys.exit(f"World '{name}' is not formulated yet. Run: python -m cgeval world {name}")
    return World.load(path)


def save_result(name: str, kind: str, result: dict, *, replace: bool = False) -> Path:
    """Store a result. A recorded pipeline measurement is never overwritten by a later run:
    that run is a control and is stored beside it."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}-{kind}.json"
    if kind == "pipeline" and path.is_file() and not replace:
        path = RESULTS_DIR / f"{name}-control.json"
        print(f"  {name}-pipeline.json is the recorded measurement and is kept; this run is stored as {path.name}")
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    return path


def show(result: dict) -> None:
    ok = measures.passed(result)
    rows = [
        ("placement: right parent", f"{result['placement']:.1%}", ">= 95 %", ok["placement"]),
        ("slot assignment (pairwise F1)", f"{result['slot_f1']:.3f}", ">= 0.90", ok["slot_f1"]),
        ("conflicts and supersessions detected", f"{result['findings_detected']:.1%} at {result['false_alarms']:.1%} false alarms", ">= 90 % at <= 5 %", ok["findings"]),
        ("expected statement injected (questions)", f"{result['questions']:.1%}", ">= 95 %", ok["questions"]),
        ("expected rules injected (work orders)", f"{result['work_orders']:.1%}", ">= 90 %", ok["work_orders"]),
        ("read latency p95", f"{result['latency_p95_ms']:.1f} ms", "<= 50 ms", ok["latency"]),
        ("injected characters, median", f"{result['chars_median']:.0f}", "<= 3000", ok["chars"]),
    ]
    width = max(len(row[0]) for row in rows)
    print(f"\n{result['world']}: {result['statements']} statements")
    for label, value, target, good in rows:
        print(f"  {'ok ' if good else 'MISS'} {label.ljust(width)}  {value}   (target {target})")
    extra = (
        f"  extracted {result['extracted']:.1%}, node {result['node_correct']:.1%}, aspect {result['aspect_correct']:.1%}, "
        f"value {result['value_correct']:.1%}; duplicates merged {result['duplicates_merged']:.1%}; "
        f"noise prompts with injection {result['noise_prompts_with_injection']:.0%}; "
        f"chars p95 {result['chars_p95']:.0f}, max {result['chars_max']}"
    )
    print(extra)


def command_world(name: str) -> None:
    theme, seed = WORLDS[name]
    world = formulate(generate(name, theme, seed), Llm())
    WORLDS_DIR.mkdir(parents=True, exist_ok=True)
    world.save(WORLDS_DIR / f"{name}.json")
    print(f"{name}: {len(world.statements)} utterances, {len(world.questions)} questions, {len(world.work_orders)} work orders")
    for statement in world.statements[:6]:
        print("  -", statement.utterance)


def command_truth(name: str) -> dict:
    world = load_world(name)
    with tempfile.TemporaryDirectory(prefix="cg-eval-") as home:
        run = run_truth(world, Path(home))
        try:
            result = measures.measure(run)
        finally:
            run.close()
    show(result)
    save_result(name, "truth", result)
    return result


def _pipeline_home(name: str) -> Path:
    return WORK_DIR / name / "home"


def command_pipeline(name: str) -> dict:
    world = load_world(name)
    home = _pipeline_home(name)
    if home.exists():
        shutil.rmtree(home)
    home.mkdir(parents=True)
    started = time.time()

    def progress(done: int, total: int) -> None:
        if done % 25 == 0 or done == total:
            print(f"  {done}/{total} utterances, {time.time() - started:.0f} s", flush=True)

    run = run_pipeline(world, home, progress=progress)
    (home.parent / "produced.json").write_text(json.dumps(run.produced), encoding="utf-8")
    try:
        result = measures.measure(run)
        result["llm"] = run.service.llm.statistics()
        result["service_counters"] = dict(run.service.counters)
    finally:
        run.close()
    show(result)
    save_result(name, "pipeline", result)
    return result


def reopen(name: str) -> Run:
    world = load_world(name)
    home = _pipeline_home(name)
    if not (home.parent / "produced.json").is_file():
        sys.exit(f"No pipeline graph for '{name}'. Run: python -m cgeval pipeline {name}")
    run = open_run(world, home)
    run.produced = {int(k): v for k, v in json.loads((home.parent / "produced.json").read_text()).items()}
    return run


def command_measure(name: str) -> dict:
    run = reopen(name)
    try:
        result = measures.measure(run)
    finally:
        run.close()
    # What only the pipeline run itself knows is carried over from the result of that run:
    # the graph on disk belongs to the latest one, which is a control if a recorded one exists.
    control = RESULTS_DIR / f"{name}-control.json"
    previous = control if control.is_file() else RESULTS_DIR / f"{name}-pipeline.json"
    if previous.is_file():
        earlier = json.loads(previous.read_text(encoding="utf-8"))
        result.update({key: earlier[key] for key in ("build_seconds", "llm", "service_counters") if earlier.get(key) is not None})
    show(result)
    save_result(name, "pipeline", result)
    return result


def command_benefit(scale: int = 0, model: str = "claude-haiku-5-5") -> dict:
    from . import benefit

    with tempfile.TemporaryDirectory(prefix="cg-benefit-") as home:
        bench = benefit.build(Path(home), scale, Llm())
        try:
            counts = bench.graph.store.counts()
            print(f"graph: {counts['nodes']} nodes, {counts['statements_active']} active statements, {counts['conflicts_open']} open conflicts")
            result = benefit.run(bench, model, Llm())
            result["graph_counts"] = counts
        finally:
            bench.close()
    benefit.save(result, RESULTS_DIR / f"benefit-{model}-{scale}.json")
    print(f"\nagent {model}, {result['tasks']} tasks, {scale} unrelated statements")
    for condition, row in result["summary"].items():
        low, high = row["ci95"]
        print(
            f"  {condition:7} compliance {row['compliance']:.1%} [{low:.1%}, {high:.1%}]  "
            f"all rules met {row['all_rules_met']:.0%}  context ~{row['context_tokens_estimate']} tokens"
        )
    return result


def command_scale(agent_statements: int, total: int) -> dict:
    from . import scale

    home = WORK_DIR / "scale" / "home"  # kept, so that the graph can be looked at afterwards
    if home.parent.exists():
        shutil.rmtree(home.parent)
    home.mkdir(parents=True)
    result = scale.run(home, agent_statements=agent_statements, total=total)
    scale.save(result, RESULTS_DIR)
    counts = result["counts"]
    print(
        f"scale: {result['statements_total']} statements ({result['agent_statements_produced']} by agents in "
        f"{result['agent_seconds']} s), {counts['nodes']} nodes"
    )
    print(
        f"  read p50 {result['read_ms_p50']} ms, p95 {result['read_ms_p95']} ms, max {result['read_ms_max']} ms; "
        f"write p50 {result['write_ms_p50']:.1f} ms, p95 {result['write_ms_p95']:.1f} ms"
    )
    print(
        f"  unassigned {result['unassigned_share']:.1%} of nodes; "
        f"{result['conflicts_per_1000_agent_statements']:.1f} conflicts per 1,000 agent statements; outcomes {result['agent_outcomes']}"
    )
    print(
        f"  open conflicts by origin: {result['conflicts_by_origin']}; on the project node alone: "
        f"{result['conflicts_on_the_project_node']}; {result['statements_in_conflicts']} statements involved, "
        f"largest conflict {result['largest_conflict']}"
    )
    return result


def command_e2e(count: int = 24, model: str = "claude-haiku-5-5") -> dict:
    from . import e2e

    result = e2e.run(WORK_DIR / "e2e", count=count, model=model)
    e2e.save(result, RESULTS_DIR / f"e2e-{model}.json")
    served = result["service_counters"]
    print(f"\nreal sessions, agent {model}, {result['tasks']} tasks per arm")
    for condition, row in result["summary"].items():
        low, high = row["ci95"]
        print(f"  {condition:15} compliance {row['compliance']:.1%} [{low:.1%}, {high:.1%}]  all rules met {row['all_rules_met']:.0%}")
    print(f"  the service answered {served['prompts']} prompts and injected {served['statements_injected']} statements")
    return result


def command_phrasing(label: str = "current", show_failures: bool = False) -> dict:
    from . import phrasing

    path = WORLDS_DIR / "phrasing.json"
    if not path.is_file():
        phrasing.save(phrasing.generate(Llm()), path)
    prompts = phrasing.load(path)
    result = {split: phrasing.measure(prompts, split) for split in ("dev", "test")}
    store = RESULTS_DIR / "phrasing.json"
    recorded = json.loads(store.read_text(encoding="utf-8")) if store.is_file() else {}
    recorded[label] = result
    store.write_text(json.dumps(recorded, indent=1, ensure_ascii=False), encoding="utf-8")
    for split, row in result.items():
        kinds = ", ".join(f"{kind} {row[kind]['right']:.0%} ({row[kind]['prompts']})" for kind in ("work", "howto", "fact", "chat", "offtopic"))
        print(
            f"{label} / {split} ({row['prompts']} prompts): rules where needed {row['rules_where_needed']:.1%} "
            f"(en {row['rules_where_needed_en']:.0%}, de {row['rules_where_needed_de']:.0%}), "
            f"rules where not needed {row['rules_where_not_needed']:.1%}; right per kind: {kinds}"
        )
    if show_failures:
        print("\nfailures on the development half:")
        for line in phrasing.failures(prompts):
            print("  " + line)
    return result


def main(argv: list[str]) -> int:
    if len(argv) < 1 or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "benefit":
        command_benefit(int(argv[1]) if len(argv) > 1 else 0, argv[2] if len(argv) > 2 else "claude-haiku-5-5")
        return 0
    if argv[0] == "phrasing":
        command_phrasing(argv[1] if len(argv) > 1 else "current", "failures" in argv[2:])
        return 0
    if argv[0] == "e2e":
        command_e2e(int(argv[1]) if len(argv) > 1 else 24, argv[2] if len(argv) > 2 else "claude-haiku-5-5")
        return 0
    if argv[0] == "scale":
        command_scale(int(argv[1]) if len(argv) > 1 else 3000, int(argv[2]) if len(argv) > 2 else 10500)
        return 0
    command, names = argv[0], argv[1:] or list(WORLDS)
    handlers = {"world": command_world, "truth": command_truth, "pipeline": command_pipeline, "measure": command_measure}
    if command not in handlers:
        print(__doc__)
        return 1
    for name in names:
        handlers[command](name)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
