"""A real service on a home, and the hook the way Claude Code runs it.

The benchmarks call the product's code directly wherever that tells the same
story. Two things can only be seen from outside: what a whole session does with
the plugin loaded, and how long a prompt really waits - for the hook process,
its request and the read behind it.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import yaml

from contextgraph import client, paths
from contextgraph.llm import SESSION_VARIABLES

from .records import REPO, work_dir
from .stats import spread

PLUGIN = REPO / "plugin"
CLI = str(PLUGIN / "bin" / "cg")
HOOK = str(PLUGIN / "bin" / "cg-hook.py")
#: The first start of a service creates its environment; that can take minutes.
START_TIMEOUT = 300
#: Prompts sent before the clock starts, so that the graph is open and the model loaded.
WARM_UP = 5
#: How often the cheap side measurements are taken: a session that is not bound, a bare interpreter.
SIDE_SAMPLES = 30


def free_port() -> int:
    """The port of a service of the evaluation: ``CGEVAL_PORT`` if set, else one that is free."""
    if os.environ.get("CGEVAL_PORT"):
        return int(os.environ["CGEVAL_PORT"])
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def environment(home: Path, port: int) -> dict[str, str]:
    """The environment of a fresh top-level session that talks to an isolated service."""
    own = {"CG_INTERNAL", "VIRTUAL_ENV", *SESSION_VARIABLES}
    env = {name: value for name, value in os.environ.items() if name not in own}
    # A session finds the machine's ``python3`` for its hooks, not the interpreter of the
    # environment this evaluation happens to run in.
    mine = Path(sys.prefix, "bin").resolve()
    env["PATH"] = os.pathsep.join(folder for folder in env.get("PATH", "").split(os.pathsep) if folder and Path(folder).resolve() != mine)
    env.update({"CG_HOME": str(home), "CG_PORT": str(port)})
    # The service's own model calls never write into the answers the evaluation keeps.
    env["CG_LLM_CACHE"] = str(home / "cache" / "llm")
    # One environment for every service of the evaluation, instead of a new one per home.
    env.setdefault("UV_PROJECT_ENVIRONMENT", str(work_dir() / "service-venv"))
    return env


@contextmanager
def service(home: Path) -> Iterator[dict[str, str]]:
    """The real service on a home, started and stopped the way the command line does it."""
    env = environment(home, free_port())
    subprocess.run([CLI, "start"], env=env, check=True, capture_output=True, timeout=START_TIMEOUT)
    try:
        yield env
    finally:
        subprocess.run([CLI, "stop"], env=env, check=False, capture_output=True, timeout=120)


def post(env: dict[str, str], path: str, payload: dict, timeout: float = 20.0) -> dict:
    """Ask the service of an environment, through the product's own client."""
    switched = ("CG_HOME", "CG_PORT")
    before = {name: os.environ.get(name) for name in switched}
    os.environ.update({name: env[name] for name in switched})
    try:
        return client.post(path, payload, timeout=timeout)
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def stop_capturing(home: Path, graph: str) -> None:
    """Sessions of a measurement must leave the graph as they found it: nothing they say is extracted."""
    path = home / "graphs" / graph / "settings.yaml"
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    settings["capture"] = False
    path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")


def captured(env: dict[str, str]) -> int:
    """How many prompts the service has taken down for extraction since it started."""
    return int(post(env, "/status", {}).get("counters", {}).get("captured", 0))


def session_python(env: dict[str, str]) -> str:
    """The ``python3`` that a hook command of a session resolves to."""
    return shutil.which("python3", path=env.get("PATH", "")) or sys.executable


def hook(event: str, payload: dict, env: dict[str, str], python: str) -> tuple[float, str]:
    """Run the plugin's hook as a process. Returns its wall time in milliseconds and what it printed."""
    started = time.perf_counter()
    done = subprocess.run([python, HOOK, event], input=json.dumps(payload), capture_output=True, text=True, env=env, timeout=120, check=False)
    return (time.perf_counter() - started) * 1000, done.stdout


def _context(printed: str) -> str:
    try:
        return json.loads(printed)["hookSpecificOutput"]["additionalContext"] if printed.strip() else ""
    except (ValueError, KeyError, TypeError):
        return ""


def hook_latency(home: Path, graph: str, prompts: list[str]) -> dict:
    """What a prompt waits for: the whole ``UserPromptSubmit`` hook, against the real service on a graph.

    One bound session says every prompt, as a session would. Beside it, for scale: the
    same reads over HTTP without a hook process around them, the hook of a session that
    is not bound to any graph (what every other session on the machine pays) and the
    start of the bare interpreter.
    """
    stop_capturing(home, graph)
    with service(home) as env, tempfile.TemporaryDirectory(prefix="cg-hook-") as cwd, tempfile.TemporaryDirectory(prefix="cg-hook-") as elsewhere:
        python = session_python(env)
        Path(cwd, paths.REPO_FILE).write_text(f"version: 1\ngraph: {graph}\n", encoding="utf-8")
        session = {"session_id": "hook-timing", "cwd": cwd}
        hook("session-start", {**session, "source": "startup"}, env, python)
        for text in prompts[:WARM_UP]:
            hook("prompt", {**session, "prompt": text}, env, python)
        status = post(env, "/status", {"session": "hook-timing", "cwd": cwd})
        if (status.get("session") or {}).get("graph") != graph:
            raise RuntimeError(f"the session-start hook did not bind the session to '{graph}'")
        if captured(env):
            raise RuntimeError("the service captures prompts although capture was switched off; nothing was timed")

        waits: list[float] = []
        sizes: list[int] = []
        for text in prompts:
            wait, printed = hook("prompt", {**session, "prompt": text}, env, python)
            waits.append(wait)
            sizes.append(len(_context(printed)))

        other = {"session": "http-timing", "cwd": cwd}
        post(env, "/command", {**other, "arguments": graph})
        round_trips: list[float] = []
        reads: list[float] = []
        for text in prompts:
            started = time.perf_counter()
            answer = post(env, "/prompt", {**other, "text": text})
            round_trips.append((time.perf_counter() - started) * 1000)
            reads.append(float(answer.get("milliseconds", 0.0)))

        unbound = [hook("prompt", {"session_id": f"nobody-{number}", "cwd": elsewhere, "prompt": prompts[number % len(prompts)]}, env, python)[0] for number in range(SIDE_SAMPLES)]
        bare = []
        for _ in range(SIDE_SAMPLES):
            started = time.perf_counter()
            subprocess.run([python, "-c", "pass"], env=env, check=False)
            bare.append((time.perf_counter() - started) * 1000)
        version = subprocess.run([python, "--version"], capture_output=True, text=True, check=False).stdout.strip()
        counters = post(env, "/status", {}).get("counters", {})
    return {
        "what": "wall time of the plugin's UserPromptSubmit hook process for one bound session, against the real service",
        "python": f"{version} ({python})",
        "hook_ms": spread(waits),
        "http_ms": spread(round_trips),
        "read_ms": spread(reads),
        "hook_unbound_ms": spread(unbound),
        "interpreter_ms": spread(bare),
        "injected_chars_median": statistics.median(sizes) if sizes else 0,
        "service_counters": {key: counters.get(key, 0) for key in ("prompts", "statements_injected", "captured")},
    }
