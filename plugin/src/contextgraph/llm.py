"""The only door to a language model: ``claude -p`` as a subprocess.

Only the write path and the checker come through here; reading never does.

The service is long-lived and was started by whichever session came first, so
its own environment says nothing about the session that triggers a call. The
environment of every call is therefore built here, per call:

``vertex``        force Vertex: ``CLAUDE_CODE_USE_VERTEX=1`` plus project and region
``subscription``  force the subscription login: no provider or API-key variables
``auto``          whatever the calling session uses, as captured by its hook

Models are always passed as full ids, never as aliases. Every call sets
``CG_INTERNAL=1`` so that the plugin's own hooks stay silent inside it, and
runs in safe mode so that no other hook, plugin or MCP server is loaded.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import paths
from .config import GlobalConfig

#: Variables that select Vertex AI. The hook reports these (and only non-secret
#: routing variables like them) for the calling session.
VERTEX_VARIABLES = (
    "CLAUDE_CODE_USE_VERTEX",
    "ANTHROPIC_VERTEX_PROJECT_ID",
    "CLOUD_ML_REGION",
    "ANTHROPIC_VERTEX_BASE_URL",
)
_VERTEX_PREFIX = "VERTEX_REGION_"
#: Other provider switches; they must not leak into a call that forces a provider.
OTHER_PROVIDER_VARIABLES = ("CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_FOUNDRY")
#: Direct API credentials; with these set the CLI would not use the subscription.
API_KEY_VARIABLES = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL")
#: What a hook may report about its session: routing only, never credentials.
ROUTING_VARIABLES = (*VERTEX_VARIABLES, *OTHER_PROVIDER_VARIABLES, "GOOGLE_APPLICATION_CREDENTIALS", "GOOGLE_CLOUD_PROJECT")
#: Variables that tie a process to one interactive session. A nested call must not inherit them.
SESSION_VARIABLES = (
    "CLAUDECODE",
    "CLAUDE_CODE_ENTRYPOINT",
    "CLAUDE_CODE_SESSION_ID",
    "CLAUDE_CODE_CHILD_SESSION",
    "CLAUDE_CODE_SESSION_ATTENDED",
    "CLAUDE_CODE_MESSAGING_SOCKET",
    "CLAUDE_CODE_MESSAGING_TOKEN",
    "CLAUDE_CODE_CHILD_NOTES_DIR",
    "CLAUDE_PID",
    "CLAUDE_EFFORT",
    "CLAUDE_PLUGIN_ROOT",
    "CLAUDE_PLUGIN_DATA",
    "CLAUDE_PROJECT_DIR",
    "AI_AGENT",
)

_TRUE = {"1", "true", "yes", "on"}
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_CACHE_LIMIT = 4000
_TIMEOUT_SECONDS = 180


class LlmError(Exception):
    """The model could not be reached or did not answer usably."""


def is_routing_variable(name: str) -> bool:
    return name in ROUTING_VARIABLES or name.startswith(_VERTEX_PREFIX)


@dataclass(frozen=True, slots=True)
class Route:
    """Where one call goes: the effective provider, the model ids and the process environment."""

    provider: str
    extract_model: str
    check_model: str
    environment: dict[str, str]


def route(
    provider: str,
    config: GlobalConfig,
    *,
    base: Mapping[str, str] | None = None,
    caller: Mapping[str, str] | None = None,
) -> Route:
    """Build the environment for one ``claude -p`` call.

    ``base`` is the environment of this process, ``caller`` the routing
    variables the calling session's hook reported.
    """
    env = {k: v for k, v in (os.environ if base is None else base).items() if k not in SESSION_VARIABLES}

    def without_vertex() -> None:
        for name in [k for k in env if k in VERTEX_VARIABLES or k.startswith(_VERTEX_PREFIX)]:
            del env[name]

    def without(names: tuple[str, ...]) -> None:
        for name in names:
            env.pop(name, None)

    if provider == "vertex":
        without(OTHER_PROVIDER_VARIABLES)
        project = config.vertex_project or env.get("ANTHROPIC_VERTEX_PROJECT_ID", "")
        if not project:
            raise LlmError("provider 'vertex' needs vertex.project in ~/.contextgraph/config.yaml")
        env["CLAUDE_CODE_USE_VERTEX"] = "1"
        env["ANTHROPIC_VERTEX_PROJECT_ID"] = project
        if config.vertex_region:
            env["CLOUD_ML_REGION"] = config.vertex_region
        effective = "vertex"
    elif provider == "subscription":
        without_vertex()
        without(OTHER_PROVIDER_VARIABLES)
        without(API_KEY_VARIABLES)
        effective = "subscription"
    elif provider == "auto":
        # As inherited from the caller: replace this process's routing with the session's.
        without_vertex()
        without(OTHER_PROVIDER_VARIABLES)
        env.update({k: v for k, v in (caller or {}).items() if is_routing_variable(k) and v})
        effective = "vertex" if env.get("CLAUDE_CODE_USE_VERTEX", "").lower() in _TRUE else "subscription"
    else:
        raise LlmError(f"unknown provider '{provider}'")

    env["CG_INTERNAL"] = "1"
    models = config.models_for(effective)
    return Route(effective, models.extract, models.check, env)


@dataclass(frozen=True, slots=True)
class Reply:
    text: str
    model: str
    seconds: float = 0.0
    cost_usd: float = 0.0
    cached: bool = False


def parse_json(text: str) -> Any:
    """JSON out of a model answer, with or without a code fence or prose around it.

    Whichever opens first - a list or an object - is tried first, from its first
    opening to its last closing bracket.
    """
    fenced = _FENCE.search(text)
    body = fenced.group(1) if fenced else text
    pairs = sorted((("[", "]"), ("{", "}")), key=lambda pair: body.find(pair[0]) if pair[0] in body else len(body))
    for opening, closing in pairs:
        start, end = body.find(opening), body.rfind(closing)
        if start != -1 and end > start:
            try:
                return json.loads(body[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON found in the model answer")


Runner = Callable[[list[str], str, dict[str, str], float], tuple[int, str, str]]


def _run_cli(command: list[str], prompt: str, environment: dict[str, str], timeout: float) -> tuple[int, str, str]:
    """Run the CLI in a neutral directory with the prompt on stdin."""
    with tempfile.TemporaryDirectory(prefix="cg-llm-") as neutral:
        done = subprocess.run(
            command, input=prompt, capture_output=True, text=True, env=environment, cwd=neutral, timeout=timeout, check=False
        )
    return done.returncode, done.stdout, done.stderr


class Llm:
    """Cached, retried, single-turn calls without tools."""

    def __init__(
        self,
        *,
        runner: Runner | None = None,
        cache_dir: Path | None = None,
        attempts: int = 3,
        backoff_seconds: float = 3.0,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._runner = runner or _run_cli
        self._cache_dir = cache_dir
        self._attempts = attempts
        self._backoff = backoff_seconds
        self._sleep = sleep
        self._lock = threading.Lock()
        self.calls = 0
        self.cache_hits = 0
        self.cost_usd = 0.0
        self.last_error: str | None = None

    # --- public ------------------------------------------------------------------

    def ask(self, prompt: str, *, system: str, model: str, environment: dict[str, str]) -> Reply:
        key = hashlib.sha256(f"{model}\x00{system}\x00{prompt}".encode()).hexdigest()[:32]
        cached = self._read_cache(key)
        if cached is not None:
            with self._lock:
                self.cache_hits += 1
            return cached
        reply = self._call(prompt, system, model, environment)
        self._write_cache(key, reply)
        return reply

    def ask_json(self, prompt: str, *, system: str, model: str, environment: dict[str, str]) -> Any:
        """Ask and parse JSON; one more attempt with an explicit reminder if the answer is not JSON."""
        reply = self.ask(prompt, system=system, model=model, environment=environment)
        try:
            return parse_json(reply.text)
        except ValueError:
            reminder = prompt + "\n\nRespond ONLY with valid JSON."
            reply = self.ask(reminder, system=system, model=model, environment=environment)
            try:
                return parse_json(reply.text)
            except ValueError as error:
                self.last_error = f"model did not return JSON: {reply.text[:200]!r}"
                raise LlmError(self.last_error) from error

    def statistics(self) -> dict:
        return {"calls": self.calls, "cache_hits": self.cache_hits, "cost_usd": round(self.cost_usd, 4), "last_error": self.last_error}

    # --- the call ----------------------------------------------------------------

    def _call(self, prompt: str, system: str, model: str, environment: dict[str, str]) -> Reply:
        command = [
            os.environ.get("CG_CLAUDE_BIN", "claude"),
            "-p",
            "--model", model,
            "--output-format", "json",
            "--tools", "",
            "--disable-slash-commands",
            "--no-session-persistence",
            "--strict-mcp-config",
            "--safe-mode",
            "--system-prompt", system,
        ]  # fmt: skip
        problem = "no attempt made"
        for attempt in range(self._attempts):
            if attempt:
                self._sleep(self._backoff * attempt)
            started = time.monotonic()
            try:
                code, out, err = self._runner(command, prompt, environment, _TIMEOUT_SECONDS)
            except FileNotFoundError:
                problem = "the claude CLI was not found on PATH"
                break
            except subprocess.TimeoutExpired:
                problem = f"no answer within {_TIMEOUT_SECONDS} s"
                continue
            except OSError as error:
                problem = f"cannot start the claude CLI: {error}"
                break
            try:
                answer = json.loads(out)
            except json.JSONDecodeError:
                problem = f"exit code {code}: {(err or out).strip()[:300]}"
                continue
            if isinstance(answer, list):  # some versions print the event list
                answer = next((a for a in reversed(answer) if isinstance(a, dict) and a.get("type") == "result"), {})
            if code != 0 or answer.get("is_error") or not isinstance(answer.get("result"), str):
                problem = str(answer.get("result") or err or f"exit code {code}").strip()[:300]
                continue
            reply = Reply(
                text=answer["result"],
                model=model,
                seconds=time.monotonic() - started,
                cost_usd=float(answer.get("total_cost_usd") or 0.0),
            )
            with self._lock:
                self.calls += 1
                self.cost_usd += reply.cost_usd
                self.last_error = None
            return reply
        with self._lock:
            self.last_error = problem
        raise LlmError(problem)

    # --- cache -------------------------------------------------------------------

    def _cache_path(self, key: str) -> Path:
        return (self._cache_dir or paths.llm_cache_dir()) / f"{key}.json"

    def _read_cache(self, key: str) -> Reply | None:
        try:
            stored = json.loads(self._cache_path(key).read_text(encoding="utf-8"))
            return Reply(text=stored["text"], model=stored["model"], cached=True)
        except (OSError, ValueError, KeyError):
            return None

    def _write_cache(self, key: str, reply: Reply) -> None:
        path = self._cache_path(key)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            temporary.write_text(
                json.dumps({"model": reply.model, "text": reply.text, "seconds": round(reply.seconds, 2), "cost_usd": reply.cost_usd}),
                encoding="utf-8",
            )
            temporary.replace(path)
            self._trim(path.parent)
        except OSError:
            pass  # a cache that cannot be written is not an error

    def _trim(self, folder: Path) -> None:
        """Keep the cache bounded: every so often, drop the oldest entries."""
        if self.calls % 200 != 1:
            return
        entries = sorted(folder.glob("*.json"), key=lambda p: p.stat().st_mtime)
        for stale in entries[: max(0, len(entries) - _CACHE_LIMIT)]:
            stale.unlink(missing_ok=True)
