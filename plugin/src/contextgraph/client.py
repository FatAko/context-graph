"""Talking to the local service. Standard library only, Python 3.9 compatible.

The hook, the MCP server, the status line and the CLI are thin clients: they
run under whatever ``python3`` the machine has and must start in milliseconds.
Everything heavy lives in the service, which they reach over HTTP on
127.0.0.1 - and start on demand.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import __version__, paths
from .errors import ContextGraphError

#: What a client may report about its session's model provider: routing, never credentials.
ROUTING_VARIABLES = (
    "CLAUDE_CODE_USE_VERTEX",
    "ANTHROPIC_VERTEX_PROJECT_ID",
    "CLOUD_ML_REGION",
    "ANTHROPIC_VERTEX_BASE_URL",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_FOUNDRY",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "GOOGLE_CLOUD_PROJECT",
)
VERTEX_REGION_PREFIX = "VERTEX_REGION_"

#: The service log is rotated once at start when it has grown beyond this.
MAX_LOG_BYTES = 5 * 1024 * 1024
_UV_FALLBACKS = ("~/.local/bin/uv", "/opt/homebrew/bin/uv", "/usr/local/bin/uv", "~/.cargo/bin/uv")


class ServiceError(ContextGraphError):
    """The service answered with an error, or could not be reached."""

    def __init__(self, message, status=0):
        super().__init__(message)
        self.status = status


def is_routing_variable(name):
    return name in ROUTING_VARIABLES or name.startswith(VERTEX_REGION_PREFIX)


def routing_snapshot(environment=None):
    """The routing variables of this process, to tell the service which provider the session uses."""
    environment = os.environ if environment is None else environment
    return {name: value for name, value in environment.items() if is_routing_variable(name) and value}


def plugin_root():
    """The plugin directory this file belongs to (``.../plugin``)."""
    return Path(__file__).resolve().parents[2]


def post(path, payload=None, timeout=8.0):
    """POST JSON to the service and return the decoded answer."""
    request = urllib.request.Request(
        f"http://127.0.0.1:{paths.port()}{path}",
        data=json.dumps(payload or {}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as error:
        try:
            message = json.loads(error.read().decode("utf-8")).get("error", "")
        except (ValueError, OSError):
            message = ""
        raise ServiceError(message or f"HTTP {error.code}", error.code) from None
    except (urllib.error.URLError, OSError, ValueError) as error:
        raise ServiceError(f"ContextGraph service is not reachable: {error}") from None


def service_status(timeout=1.0):
    """The service's status, or None if it does not answer."""
    try:
        return post("/status", {}, timeout=timeout)
    except ServiceError:
        return None


def find_uv():
    found = shutil.which("uv")
    if found:
        return found
    for candidate in _UV_FALLBACKS:
        path = Path(candidate).expanduser()
        if path.is_file() and os.access(str(path), os.X_OK):
            return str(path)
    return None


def service_command():
    """How to run the service: through uv, in an environment of its own below the home."""
    uv = find_uv()
    if uv is None:
        raise ServiceError("ContextGraph needs 'uv' to run its service (https://docs.astral.sh/uv/); it was not found.")
    return [uv, "run", "--project", str(plugin_root()), "--frozen", "--no-dev", "python", "-m", "contextgraph.service"]


def service_environment():
    environment = dict(os.environ)
    environment.pop("CG_INTERNAL", None)
    environment.setdefault("UV_PROJECT_ENVIRONMENT", str(paths.home() / "venv"))
    return environment


def start_service():
    """Start the service detached from this process. Returns at once."""
    paths.run_dir().mkdir(parents=True, exist_ok=True)
    log_file = paths.log_file()
    try:
        if log_file.stat().st_size > MAX_LOG_BYTES:
            log_file.replace(log_file.with_suffix(".log.1"))
    except OSError:
        pass
    with open(str(log_file), "ab") as log:
        subprocess.Popen(
            service_command(),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            env=service_environment(),
            start_new_session=True,
            cwd=str(paths.home()),
        )


def service_alive():
    """True if the service process exists, whether or not it answers right now."""
    try:
        os.kill(int(paths.pid_file().read_text(encoding="utf-8").strip()), 0)
        return True
    except (OSError, ValueError):
        return False


def ensure_service(wait=20.0):
    """Make sure a service of this plugin version answers; start or replace it if needed.

    Returns its status, or None if it did not come up within ``wait`` seconds
    (the first start installs dependencies and can take longer).
    """
    status = service_status()
    if status is not None and not _same_plugin(status):
        with contextlib.suppress(ServiceError):
            post("/shutdown", {}, timeout=2.0)
        _wait_until(lambda: service_status(0.5) is None, 5.0)
        status = None
    if status is None:
        started = False
        deadline = time.time() + wait
        while time.time() < deadline:
            # A live process that does not answer is busy (loading its model) or on its way
            # out; it needs patience, not a twin. Start one only when nothing is there.
            if not started and not service_alive():
                start_service()
                started = True
            time.sleep(0.25)
            status = service_status(0.8)
            if status is not None:
                break
    return status


def _same_plugin(status):
    return status.get("version") == __version__ and status.get("root") == str(plugin_root())


def _wait_until(condition, seconds):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.2)
    return False


def read_session(session_id):
    """The persisted binding of a session, or None. No service needed."""
    try:
        with open(str(paths.session_file(session_id)), encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) and data.get("graph") else None
    except (OSError, ValueError):
        return None
