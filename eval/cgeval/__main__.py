"""Command line of the evaluation.

    python -m cgeval world NAME               generate and formulate a world (stronger model); never a second time
    python -m cgeval truth NAME               build the graph from structured truth (no model) and measure
    python -m cgeval pipeline NAME            build the graph through the real write path (extraction model) and measure
    python -m cgeval measure RUN              measure the kept graph of a recorded run again (no model)
    python -m cgeval derive [RUN ...]         intervals and denominators that recorded results allow (no model, no graph)
    python -m cgeval documents NAME           the document layer on notes made of a world's utterances (no model)
    python -m cgeval benefit [SCALE] [MODEL]  agent benefit benchmark; SCALE = number of unrelated statements
    python -m cgeval e2e [TASKS] [MODEL]      real Claude Code sessions with and without the plugin
    python -m cgeval phrasing                 natural phrasings, read through the real read path (development half)
    python -m cgeval changes                  changes of mind without cue words (development half)
    python -m cgeval scale [AGENT] [TOTAL]    scale test: AGENT statements by parallel agents, filled up to TOTAL

Run from the plugin folder: ``PYTHONPATH=../eval uv run python -m cgeval ...``; ``-h`` after a
command lists its options. A result that is recorded is never written again: the first run of
its kind gets the plain name, later runs are stored beside it as controls, ``--label`` names a
run, ``--no-save`` only prints. The held-out halves of the phrasing and the change set are
measured with ``--final`` only, and every such evaluation is counted.

Model answers are cached under eval/.cache, so repeating a step costs nothing.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

from .records import (
    EVAL,
    RecordExists,
    claim,
    provenance,
    read_json,
    results_dir,
    work_dir,
    worlds_dir,
    write_json,
)

os.environ.setdefault("CG_LLM_CACHE", str(EVAL / ".cache" / "llm"))
# The embedding model is shared with an installed plugin if there is one; nothing else of its home is touched.
_INSTALLED_MODELS = Path.home() / ".contextgraph" / "models"
os.environ.setdefault(
    "CG_MODEL_CACHE", str(_INSTALLED_MODELS if _INSTALLED_MODELS.is_dir() else Path.home() / ".cache" / "contextgraph" / "models")
)

from . import measure as measures  # noqa: E402
from . import product  # noqa: E402
from .checks import violated  # noqa: E402
from .formulate import formulate  # noqa: E402
from .pipeline import Run, open_run, run_pipeline, run_truth  # noqa: E402
from .world import WORLDS, World, generate  # noqa: E402

DEFAULT_AGENT = "claude-haiku-5-5"
#: The benefit benchmark's larger graph: this many statements about other components.
LARGE_SCALE = 790


class Record:
    """Where the result of the running command goes - settled before the command starts."""

    def __init__(self, arguments: argparse.Namespace, stem: str, *, then: str = ""):
        self.command = "python -m cgeval " + " ".join(arguments.argv)
        label = getattr(arguments, "label", "")
        self.path = None if getattr(arguments, "no_save", False) else claim(stem, label=label, then=then)
        if self.path is not None and not label and self.path.stem != stem:
            print(f"  {stem}.json is a recorded result and is kept; this run is stored as {self.path.name}")

    @property
    def name(self) -> str:
        """The name of the run: the stem of its file, or ``trial`` for a run that is not kept."""
        return self.path.stem if self.path else "trial"

    def save(self, result: dict) -> dict:
        result["run"] = provenance(self.command)
        if self.path is None:
            print("  not stored (--no-save)")
        else:
            write_json(self.path, result)
            print(f"  stored as {self.path}")
        return result


def load_world(name: str) -> World:
    path = worlds_dir() / f"{name}.json"
    if not path.is_file():
        sys.exit(f"World '{name}' is not formulated yet. Run: python -m cgeval world {name}")
    return World.load(path)


def _percent(share: float | None) -> str:
    return "  n/a" if share is None else f"{share:.1%}"


def _counted(result: dict, name: str) -> str:
    """A proportion with what it was counted on: ``91.2% (31 of 34) [77.0% .. 97.0%]``."""
    measured = result["proportions"][name]
    low, high = measured["ci95"]
    return f"{_percent(measured['share'])} ({measured['count']} of {measured['of']}) [{low:.1%} .. {high:.1%}]"


def show(result: dict) -> None:
    ok, strict, targets = measures.passed(result), measures.passed_strict(result), measures.TARGETS
    # The target on findings has two halves; each row is judged by its own.
    rows = [
        ("placement: right parent, of the nodes created", _counted(result, "placement"), ">= 95 %", ok["placement"]),
        ("  of the nodes the truth expects", _counted(result, "placement_of_all"), ">= 95 %", strict["placement"]),
        ("slot assignment (pairwise F1)", f"{result['slot_f1']:.3f}", ">= 0.90", ok["slot_f1"]),
        ("conflicts and supersessions detected", _counted(result, "findings_detected"), ">= 90 %",
         result["findings_detected"] >= targets["findings_detected"]),
        ("  false alarms: pairs the truth does not pair", _counted(result, "false_alarms"), "<= 5 %",
         result["false_alarms"] <= targets["false_alarms"]),
        ("  detected, counted strictly", _counted(result, "findings_detected_strict"), ">= 90 %",
         result["findings_detected_strict"] >= targets["findings_detected"]),
        ("  false alarms with flags of the wrong kind", _counted(result, "false_alarms_strict"), "<= 5 %",
         result["false_alarms_strict"] <= targets["false_alarms"]),
        ("expected statement injected (questions)", _counted(result, "questions"), ">= 95 %", ok["questions"]),
        ("expected rules injected (work orders)", _counted(result, "work_orders"), ">= 90 %", ok["work_orders"]),
        ("read latency p95, the reader alone", f"{result['latency_p95_ms']:.1f} ms", "<= 50 ms", ok["latency"]),
        ("injected characters, median", f"{result['chars_median']:.0f}", "<= 3000", ok["chars"]),
    ]  # fmt: skip
    width = max(len(row[0]) for row in rows)
    print(f"\n{result['world']}: {result['statements']} statements")
    for label, value, target, good in rows:
        print(f"  {'ok  ' if good else 'MISS'} {label.ljust(width)}  {value}   (target {target})")
    met = f"{sum(ok.values())} of {len(ok)} targets met as the acceptance run counted them, {sum(strict.values())} of {len(strict)} counted strictly"
    print(f"  {met}")
    low, high = result["proportions"]["work_orders"]["ci95_by_order"]
    conflicts = result["conflicts"]
    print(
        f"  work orders, interval over whole orders [{low:.1%} .. {high:.1%}]; "
        f"supersessions replaced directly {result['supersessions_replaced_directly']}; conflicts: {conflicts['open']} open, "
        f"{conflicts['closed_by_the_write_path']} closed by the write path, {conflicts['decided_by_a_person']} decided by a person"
    )
    print(
        f"  extracted {result['extracted']:.1%}, node {result['node_correct']:.1%}, aspect {result['aspect_correct']:.1%}, "
        f"value {result['value_correct']:.1%}; duplicates merged {result['duplicates_merged']:.1%}; "
        f"noise prompts with injection {result['noise_prompts_with_injection']:.0%}; "
        f"chars p95 {result['chars_p95']:.0f}, max {result['chars_max']}"
    )
    show_checks(result["checks"])


def show_checks(checks: dict) -> None:
    for name in violated(checks):
        check = checks[name]
        print(f"  VIOLATED {name.replace('_', ' ')}: {check['count']}, e.g. {'; '.join(check['examples'][:3])}")


def _failed(result: dict) -> int:
    """Exit status of a measurement: 1 if the graph is in a state the product promises not to leave."""
    return 1 if violated(result["checks"]) else 0


# --- worlds ----------------------------------------------------------------------------


def command_world(arguments: argparse.Namespace) -> int:
    name = arguments.name
    path = worlds_dir() / f"{name}.json"
    if path.exists():
        # Where an answer of the writing model is no longer cached, a second formulation
        # would be another world under the same name.
        raise RecordExists(f"The world '{name}' is formulated ({path.name}); every result rests on it and it is kept.")
    theme, seed = WORLDS[name]
    world = formulate(generate(name, theme, seed), product.llm())
    world.save(path)
    print(f"{name}: {len(world.statements)} utterances, {len(world.questions)} questions, {len(world.work_orders)} work orders")
    for statement in world.statements[:6]:
        print("  -", statement.utterance)
    return 0


def command_truth(arguments: argparse.Namespace) -> int:
    record = Record(arguments, f"{arguments.name}-truth")
    world = load_world(arguments.name)
    with tempfile.TemporaryDirectory(prefix="cg-eval-") as home:
        run = run_truth(world, Path(home))
        try:
            result = measures.measure(run)
        finally:
            run.close()
    show(result)
    record.save(result)
    return _failed(result)


def command_pipeline(arguments: argparse.Namespace) -> int:
    name = arguments.name
    trial = arguments.limit is not None
    if trial:
        arguments.no_save = True  # a part of a world is a trial of the machinery, never a measurement
    record = Record(arguments, f"{name}-pipeline", then=f"{name}-control")
    world = load_world(name)
    kept = work_dir() / record.name
    if kept.exists():
        shutil.rmtree(kept)  # no record points at it: a trial, or a run that never finished
    home = kept / "home"
    home.mkdir(parents=True)
    llm = product.llm(kept / "llm-cache" if arguments.fresh else None)
    started = time.time()

    def progress(done: int, total: int) -> None:
        if done % 25 == 0 or done == total:
            print(f"  {done}/{total} utterances, {time.time() - started:.0f} s", flush=True)

    run = run_pipeline(world, home, llm=llm, progress=progress, limit=arguments.limit)
    write_json(kept / "produced.json", {str(truth_id): ids for truth_id, ids in run.produced.items()})
    try:
        result = measures.measure(run)
        result["llm"] = run.service.llm.statistics()
        result["service_counters"] = dict(run.service.counters)
    finally:
        run.close()
    result["answers"] = "sampled anew (--fresh)" if arguments.fresh else "from the cache where it has them"
    show(result)
    if trial:
        print(f"  a trial of the first {arguments.limit} utterances: the numbers above measure nothing")
    record.save(result)
    print(f"  the graph is kept in {kept}")
    return _failed(result)


def kept_run(stem: str, folder: Path | None = None) -> Path:
    """The folder that holds the graph of a recorded run.

    Runs keep their graph under their own name. Before that rule there was one folder
    per world, and each pipeline run replaced the graph of the one before: what is left
    there belongs to the control run if one was recorded, to no other run.
    """
    if folder is not None:
        candidates = [folder]
    else:
        candidates = [work_dir() / stem]
        world = stem.rpartition("-")[0]
        last = f"{world}-control" if (results_dir() / f"{world}-control.json").is_file() else f"{world}-pipeline"
        if stem == last:
            candidates.append(work_dir() / world)
    for candidate in candidates:
        if (candidate / "home").is_dir():
            return candidate
    sys.exit(f"There is no kept graph for '{stem}' (looked in: {', '.join(str(c) for c in candidates)}).")


def reopen(world: World, kept: Path) -> Run:
    produced = kept / "produced.json"
    if not produced.is_file():
        sys.exit(f"{kept} holds no pipeline graph (produced.json is missing).")
    run = open_run(world, kept / "home")
    run.produced = {int(truth_id): ids for truth_id, ids in read_json(produced).items()}
    return run


def command_measure(arguments: argparse.Namespace) -> int:
    stem = arguments.run
    recorded_file = results_dir() / f"{stem}.json"
    if not recorded_file.is_file():
        sys.exit(f"There is no recorded result {recorded_file.name}; name the run by the stem of its file.")
    recorded = read_json(recorded_file)
    record = Record(arguments, f"{stem}-remeasured", then=f"{stem}-remeasured")
    kept = kept_run(stem, Path(arguments.graph) if arguments.graph else None)
    if "world" not in recorded:
        from . import scale

        result = scale.remeasure(kept / "home", recorded, hook=arguments.hook)
        scale.show(result)
    else:
        run = reopen(load_world(recorded["world"]), kept)
        try:
            result = measures.measure(run)
        finally:
            run.close()
        show(result)
    # What only the run itself knew is carried over from its record.
    result.update({key: recorded[key] for key in ("build_seconds", "llm", "service_counters", "answers") if recorded.get(key) is not None})
    result["remeasured"] = {"run": recorded_file.name, "graph": str(kept)}
    record.save(result)
    return _failed(result)


def command_derive(arguments: argparse.Namespace) -> int:
    from . import derive

    stems = arguments.runs or derive.derivable(results_dir())
    status = 0
    for stem in stems:
        status = max(status, derive.store(stem, results_dir(), worlds_dir()))
    return status


def command_documents(arguments: argparse.Namespace) -> int:
    from . import docs

    record = Record(arguments, f"{arguments.name}-documents")
    world = load_world(arguments.name)
    with tempfile.TemporaryDirectory(prefix="cg-eval-") as home:
        result = docs.measure(world, Path(home))
    docs.show(result)
    record.save(result)
    return 0


# --- benchmarks --------------------------------------------------------------------------


def command_benefit(arguments: argparse.Namespace) -> int:
    from . import benefit

    scale, model = arguments.scale, arguments.model
    record = Record(arguments, f"benefit-{model}-{scale}")
    with tempfile.TemporaryDirectory(prefix="cg-benefit-") as home:
        bench = benefit.build(Path(home), scale, product.llm())
        try:
            counts = bench.graph.store.counts()
            print(f"graph: {counts['nodes']} nodes, {counts['statements_active']} active statements, {counts['conflicts_open']} open conflicts")
            llm = product.llm()
            result = benefit.run(bench, model, llm)
            result["graph_counts"] = counts
            result["llm"] = llm.statistics()
        finally:
            bench.close()
    print(f"\nagent {model}, {result['tasks']} tasks, {scale} unrelated statements")
    for condition, row in result["summary"].items():
        low, high = row["ci95"]
        print(
            f"  {condition:7} compliance {row['compliance']:.1%} [{low:.1%}, {high:.1%}]  "
            f"all rules met {row['all_rules_met']:.0%}  context ~{row['context_tokens_estimate']} tokens"
        )
    if result["llm"]["calls"] == 0:
        print("  every answer came from the cache: this is a replay of an earlier run, not a second sample")
    record.save(result)
    return 0


def command_e2e(arguments: argparse.Namespace) -> int:
    from . import e2e

    model, scale = arguments.model, arguments.scale
    record = Record(arguments, f"e2e-{model}" + (f"-{scale}" if scale else ""))
    result = e2e.run(work_dir() / "e2e" / record.name, count=arguments.tasks, model=model, scale=scale)
    served = result["service_counters"]
    print(f"\nreal sessions, agent {model}, {result['tasks']} tasks per arm, {result['graph_counts']['statements_active']} statements in the graph")
    for condition, row in result["summary"].items():
        low, high = row["ci95"]
        print(f"  {condition:15} compliance {row['compliance']:.1%} [{low:.1%}, {high:.1%}]  all rules met {row['all_rules_met']:.0%}")
    print(f"  the service answered {served['prompts']} prompts and injected {served['statements_injected']} statements")
    record.save(result)
    return 0


def command_phrasing(arguments: argparse.Namespace) -> int:
    from . import phrasing

    record = Record(arguments, "phrasing")
    path = worlds_dir() / "phrasing.json"
    if not path.is_file():
        phrasing.save(phrasing.generate(product.llm()), path)
    prompts = phrasing.load(path)
    with tempfile.TemporaryDirectory(prefix="cg-phrasing-") as home:
        result = phrasing.run(prompts, Path(home), final=arguments.final, name=record.name)
        failures = phrasing.failures(prompts, Path(home) / "failures") if arguments.failures else []
    phrasing.show(result)
    if failures:
        print("\nwhat goes wrong on the development half:")
        for line in failures:
            print("  " + line)
    record.save(result)
    return 0


def command_changes(arguments: argparse.Namespace) -> int:
    from . import changes

    path = worlds_dir() / "changes.json"
    if arguments.generate:
        if path.exists():
            raise RecordExists(f"The change set is written ({path.name}); every result rests on it and it is kept.")
        written = changes.generate(product.llm())
        changes.save(written, path)
        print(changes.describe(written))
        return 0
    if not path.is_file():
        sys.exit("The change set is not written yet. Run: python -m cgeval changes --generate")
    trial = arguments.limit is not None
    if trial:
        arguments.no_save = True  # a part of the set is a trial of the machinery, never a measurement
    record = Record(arguments, "changes")
    challenge = changes.load(path)
    with tempfile.TemporaryDirectory(prefix="cg-changes-") as home:
        result = changes.run(challenge, Path(home), product.llm(), final=arguments.final, limit=arguments.limit, name=record.name)
    changes.show(result, challenge, failures=arguments.failures)
    record.save(result)
    return 0


def command_scale(arguments: argparse.Namespace) -> int:
    from . import scale

    record = Record(arguments, "scale")
    kept = work_dir() / record.name  # kept, so that the graph can be looked at afterwards
    if kept.exists():
        shutil.rmtree(kept)  # no record points at it: a trial, or a run that never finished
    home = kept / "home"
    home.mkdir(parents=True)
    result = scale.run(home, agent_statements=arguments.agent, total=arguments.total, hook=not arguments.no_hook)
    scale.show(result)
    record.save(result)
    if record.path is not None:
        scale.write_samples(result, record.path)
    print(f"  the graph is kept in {kept}")
    return _failed(result)


# --- command line ------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="python -m cgeval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = top.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def command(name: str, handler, help_text: str, *, label: bool = True) -> argparse.ArgumentParser:
        added = commands.add_parser(name, help=help_text, description=help_text)
        added.set_defaults(handler=handler)
        if label:
            added.add_argument("--label", default="", help="name of this run: its result is stored as <result>-<label>, never over a recorded one")
            added.add_argument("--no-save", action="store_true", help="measure and print, store nothing")
        return added

    worlds = sorted(WORLDS)
    command("world", command_world, "generate and formulate a world; refused if it exists", label=False).add_argument("name", choices=worlds)
    command("truth", command_truth, "write the structured truth without a model and measure").add_argument("name", choices=worlds)
    pipeline = command("pipeline", command_pipeline, "say every utterance to the service as a session would, then measure")
    pipeline.add_argument("name", choices=worlds)
    pipeline.add_argument("--fresh", action="store_true", help="sample every model answer anew instead of replaying cached ones")
    pipeline.add_argument("--limit", type=int, help="only the first N utterances: a trial, never stored")
    again = command("measure", command_measure, "measure the kept graph of a recorded run again; stored beside it as <run>-remeasured")
    again.add_argument("run", help="stem of the recorded result, e.g. acceptance-control or scale")
    again.add_argument("--graph", help="folder of the kept run (holding home/), if it is not under eval/.work")
    again.add_argument("--hook", action="store_true", help="scale graphs: also time whole hook calls against a real service")
    derived = command("derive", command_derive, "recompute from recorded results what they allow; stored beside them as <run>-derived", label=False)
    derived.add_argument("runs", nargs="*", help="stems of recorded results (default: every result recorded without intervals)")
    command("documents", command_documents, "the document layer on notes made of a world's utterances").add_argument("name", choices=worlds)

    benefit = command("benefit", command_benefit, "agent benefit benchmark as direct model calls")
    benefit.add_argument("scale", nargs="?", type=int, default=0, help=f"unrelated statements in graph and chat log (reported: 0 and {LARGE_SCALE})")
    benefit.add_argument("model", nargs="?", default=DEFAULT_AGENT)
    e2e = command("e2e", command_e2e, "the benefit tasks as real Claude Code sessions, with and without the plugin")
    e2e.add_argument("tasks", nargs="?", type=int, default=48, help="tasks per arm (default: all 48)")
    e2e.add_argument("model", nargs="?", default=DEFAULT_AGENT)
    e2e.add_argument("--scale", type=int, default=0, help=f"unrelated statements in the graph ({LARGE_SCALE}: the larger graph of the benefit benchmark)")

    for name, handler, text in (
        ("phrasing", command_phrasing, "natural phrasings through the real read path"),
        ("changes", command_changes, "changes of mind without cue words through the real write path"),
    ):
        held_out = command(name, handler, text)
        held_out.add_argument("--final", action="store_true", help="also measure the held-out half; numbers only, and the evaluation is counted")
        held_out.add_argument("--failures", action="store_true", help="list what goes wrong on the development half")
        if name == "changes":
            held_out.add_argument("--generate", action="store_true", help="write the set (stronger model); refused if it exists")
            held_out.add_argument("--limit", type=int, help="only the first N utterances of the development half: a trial, never stored")

    scale = command("scale", command_scale, "parallel agents fill a graph; latency, unassigned share, conflicts, samples")
    scale.add_argument("agent", nargs="?", type=int, default=3000, help="statements the agents are asked for")
    scale.add_argument("total", nargs="?", type=int, default=10500, help="size the graph is filled up to")
    scale.add_argument("--no-hook", action="store_true", help="skip timing whole hook calls against a real service")
    return top


def main(argv: list[str]) -> int:
    arguments = parser().parse_args(argv)
    arguments.argv = argv
    try:
        return arguments.handler(arguments)
    except RecordExists as error:
        print(error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
