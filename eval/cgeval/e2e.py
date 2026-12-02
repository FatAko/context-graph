"""End to end: real Claude Code sessions, with and without the plugin.

The benefit benchmark hands the injected context to a model call directly.
This one changes nothing but the plugin: every task runs as its own
non-interactive Claude Code session, once in an empty directory without the
plugin and once in a repository that binds the Atlas graph through
``.contextgraph.yaml`` with the plugin loaded. Hooks, service start, binding,
focus and injection all happen as they do for a user.

The graph is the one of the benefit benchmark, built through the production
write path in an isolated home. Capture is switched off for these sessions so
that the tasks themselves do not change the graph between runs.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from contextgraph import client, paths
from contextgraph.llm import SESSION_VARIABLES
from contextgraph.text import slugify

from . import benefit, product

PLUGIN = Path(__file__).resolve().parents[2] / "plugin"
ARMS = ("without plugin", "with plugin")
SESSION_TIMEOUT = 600


def chosen_tasks(count: int) -> list[benefit.Task]:
    """A balanced subset: the same number of tasks at every place and of every kind."""
    by_group: dict[tuple[str, str], list[benefit.Task]] = {}
    for task in benefit.tasks():
        by_group.setdefault((task.node, task.activity), []).append(task)
    picked: list[benefit.Task] = []
    round_number = 0
    while len(picked) < count and any(len(group) > round_number for group in by_group.values()):
        picked += [group[round_number] for group in by_group.values() if len(group) > round_number]
        round_number += 1
    return picked[:count]


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def session_environment(home: Path, port: int) -> dict[str, str]:
    """The environment of a fresh top-level session that talks to the isolated service."""
    env = {name: value for name, value in os.environ.items() if name not in SESSION_VARIABLES and name != "CG_INTERNAL"}
    env.update({"CG_HOME": str(home), "CG_PORT": str(port)})
    return env


def run_session(prompt: str, cwd: Path, model: str, with_plugin: bool, env: dict[str, str]) -> str:
    command = [
        os.environ.get("CG_CLAUDE_BIN", "claude"), "-p",
        "--model", model,
        "--output-format", "json",
        "--tools", "",
        "--setting-sources", "project,local",
        "--no-session-persistence",
        "--append-system-prompt", benefit.AGENT_SYSTEM,
    ]  # fmt: skip
    if with_plugin:
        command += ["--plugin-dir", str(PLUGIN)]
    for _ in range(2):
        done = subprocess.run(command, input=prompt, cwd=cwd, env=env, capture_output=True, text=True, timeout=SESSION_TIMEOUT, check=False)
        try:
            answer = json.loads(done.stdout)
        except json.JSONDecodeError:
            continue
        if not answer.get("is_error") and isinstance(answer.get("result"), str):
            return answer["result"]
    raise RuntimeError(f"session failed: {done.stderr.strip()[-300:] or done.stdout.strip()[-300:]}")


def run(work: Path, *, count: int = 24, model: str = "claude-haiku-5-5", workers: int = 4) -> dict:
    home = work / "home"
    if work.exists():
        shutil.rmtree(work)
    home.mkdir(parents=True)
    port = free_port()

    # 1. The team's rules, said to the graph through the production write path.
    bench = benefit.build(home, 0, product.llm())
    counts = bench.graph.store.counts()
    bench.close()
    settings = paths.graph_dir(benefit.GRAPH) / "settings.yaml"
    settings.write_text(settings.read_text(encoding="utf-8").replace("capture: true", "capture: false"), encoding="utf-8")

    # 2. One directory per task: a repository bound to the graph, and an empty one.
    env = session_environment(home, port)
    tasks = chosen_tasks(count)
    jobs = []
    for task in tasks:
        for arm in ARMS:
            cwd = work / "projects" / arm.replace(" ", "-") / slugify(task.key)
            cwd.mkdir(parents=True)
            if arm == "with plugin":
                focus = f"focus: {slugify(task.node)}\n" if task.node else ""
                (cwd / paths.REPO_FILE).write_text(f"version: 1\ngraph: {benefit.GRAPH}\n{focus}", encoding="utf-8")
            jobs.append((task, arm, cwd))

    # 3. The real service, started the way the command line starts it.
    cli = [str(PLUGIN / "bin" / "cg")]
    subprocess.run([*cli, "start"], env=env, check=True, capture_output=True, timeout=300)
    os.environ.update({"CG_HOME": str(home), "CG_PORT": str(port)})
    try:

        def one(job: tuple[benefit.Task, str, Path]) -> dict:
            task, arm, cwd = job
            prompt = f"{benefit.location(task)}\n\nTask: {task.text}"
            code = benefit.extract_code(run_session(prompt, cwd, model, arm == "with plugin", env))
            checks = {rule.key: bool(rule.check(code)) for rule in task.rules}
            return {"task": task.key, "condition": arm, "context_chars": 0, "checks": checks}

        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(one, jobs))
        status = client.post("/status", {}, timeout=10)
    finally:
        subprocess.run([*cli, "stop"], env=env, check=False, capture_output=True, timeout=120)
    summary = benefit.summarize(rows)
    for row in summary.values():
        del row["context_chars_mean"], row["context_tokens_estimate"]  # not observable from outside a session
    served = status.get("counters", {})
    return {
        "model": model,
        "tasks": len(tasks),
        "graph_counts": counts,
        "service_counters": {key: served.get(key, 0) for key in ("prompts", "statements_injected", "captured")},
        "rows": rows,
        "summary": summary,
    }


def save(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
