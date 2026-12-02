"""End to end: real Claude Code sessions, with and without the plugin.

The benefit benchmark hands the injected context to a model call directly.
This one changes nothing but the plugin: every task runs as its own
non-interactive Claude Code session, once in an empty directory without the
plugin and once in a repository that binds the Atlas graph through
``.contextgraph.yaml`` with the plugin loaded. Hooks, service start, binding,
focus and injection all happen as they do for a user.

What these sessions are, and are not: one prompt each, answered with one code
block, with every tool switched off. The prompt of both arms names the place of
work, and the repository of the plugin arm carries it as its focus. The other
arm gets no context at all - it is a session without a memory, not one with a
notes file. The result says all of this about itself.

The graph is the one of the benefit benchmark, built through the production
write path in an isolated home: the team's 20 rules, and with ``scale`` that
many statements about other components around them. Capture is switched off for
these sessions so that the tasks themselves do not change the graph between runs.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from contextgraph import paths
from contextgraph.text import slugify

from . import benefit, live, product

ARMS = ("without plugin", "with plugin")
SESSION_TIMEOUT = 600
#: How every session is started. No tool is available: the answer is the model's one reply.
SESSION_FLAGS = ("-p", "--output-format", "json", "--tools", "", "--setting-sources", "project,local", "--no-session-persistence")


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


def session_command(model: str, with_plugin: bool) -> list[str]:
    command = [os.environ.get("CG_CLAUDE_BIN", "claude"), *SESSION_FLAGS, "--model", model, "--append-system-prompt", benefit.AGENT_SYSTEM]
    return [*command, "--plugin-dir", str(live.PLUGIN)] if with_plugin else command


def run_session(prompt: str, cwd: Path, model: str, with_plugin: bool, env: dict[str, str]) -> str:
    command = session_command(model, with_plugin)
    for _ in range(2):
        done = subprocess.run(command, input=prompt, cwd=cwd, env=env, capture_output=True, text=True, timeout=SESSION_TIMEOUT, check=False)
        try:
            answer = json.loads(done.stdout)
        except json.JSONDecodeError:
            continue
        if not answer.get("is_error") and isinstance(answer.get("result"), str):
            return answer["result"]
    raise RuntimeError(f"session failed: {done.stderr.strip()[-300:] or done.stdout.strip()[-300:]}")


def how_the_sessions_ran(scale: int) -> dict:
    """What a reader of the numbers has to know about these sessions."""
    return {
        "session": "one non-interactive Claude Code session per task and arm; one prompt, answered with one code block",
        "tools": "all switched off",
        "flags": [flag or '""' for flag in SESSION_FLAGS],
        "place_of_work": "named in the prompt of both arms; the repository of the plugin arm also sets it as focus",
        "without_plugin": "an empty directory and no context at all - not a notes file",
        "graph": f"the team's {len(benefit.RULES)} rules" + (f" and {scale} statements about other components" if scale else " and nothing else"),
        "capture": "off, so that the tasks do not change the graph",
    }


def run(work: Path, *, count: int = 48, model: str = "claude-haiku-5-5", scale: int = 0, workers: int = 4) -> dict:
    home = work / "home"
    if work.exists():
        shutil.rmtree(work)
    home.mkdir(parents=True)

    # 1. The team's rules, said to the graph through the production write path.
    bench = benefit.build(home, scale, product.llm())
    counts = bench.graph.store.counts()
    bench.close()
    live.stop_capturing(home, benefit.GRAPH)

    # 2. One directory per task: a repository bound to the graph, and an empty one.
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
    with live.service(home) as env:

        def one(job: tuple[benefit.Task, str, Path]) -> dict:
            task, arm, cwd = job
            prompt = f"{benefit.location(task)}\n\nTask: {task.text}"
            code = benefit.extract_code(run_session(prompt, cwd, model, arm == "with plugin", env))
            checks = {rule.key: bool(rule.check(code)) for rule in task.rules}
            return {"task": task.key, "condition": arm, "context_chars": 0, "checks": checks}

        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(one, jobs))
        served = live.post(env, "/status", {}).get("counters", {})
    summary = benefit.summarize(rows)
    for row in summary.values():
        del row["context_chars_mean"], row["context_tokens_estimate"]  # not observable from outside a session
    return {
        "model": model,
        "tasks": len(tasks),
        "scale": scale,
        "sessions": how_the_sessions_ran(scale),
        "graph_counts": counts,
        "service_counters": {key: served.get(key, 0) for key in ("prompts", "statements_injected", "captured")},
        "rows": rows,
        "summary": summary,
    }
