#!/usr/bin/env python3
"""Claude Code hook of the ContextGraph plugin.

    cg-hook.py session-start     SessionStart: bind through .contextgraph.yaml, announce the graph
    cg-hook.py prompt            UserPromptSubmit: run /context-graph commands, else inject context

Standard library only. A hook must never block or break a session: every
failure ends in silence or, for explicit commands, in a short message.
Sessions that have nothing to do with a context graph cost one file check.
"""

from __future__ import annotations

import getpass
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

COMMAND = re.compile(r"^\s*/(?:context-graph:)?context-graph(?:\s+(.*?))?\s*$", re.DOTALL)
STARTING = (
    "ContextGraph: the local service is still starting. The first start installs its dependencies and downloads the "
    "embedding model, which can take a minute or two. Try again shortly; `/context-graph status` shows the state."
)


def emit(event, text):
    if text:
        json.dump({"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}}, sys.stdout)


def request(payload, **extra):
    from contextgraph import client

    base = {
        "session": str(payload.get("session_id") or ""),
        "cwd": str(payload.get("cwd") or os.getcwd()),
        "routing": client.routing_snapshot(),
        "author": getpass.getuser(),
    }
    base.update(extra)
    return base


def session_start(payload):
    from contextgraph import client, paths

    session = str(payload.get("session_id") or "")
    if client.read_session(session) is None and paths.find_repo_file(payload.get("cwd")) is None:
        return  # nothing to do with a context graph
    if client.ensure_service(wait=20.0) is None:
        emit("SessionStart", STARTING)
        return
    answer = client.post("/session/start", request(payload, source=str(payload.get("source") or "startup")), timeout=20.0)
    emit("SessionStart", answer.get("context"))


def prompt(payload):
    from contextgraph import client, paths

    text = str(payload.get("prompt") or "")
    session = str(payload.get("session_id") or "")
    command = COMMAND.match(text)
    if command:
        if client.ensure_service(wait=25.0) is None:
            emit("UserPromptSubmit", STARTING)
            return
        try:
            answer = client.post("/command", request(payload, arguments=command.group(1) or ""), timeout=110.0)
            result = answer.get("text", "")
        except client.ServiceError as error:
            result = "The command failed: %s" % error
        emit("UserPromptSubmit", "CONTEXT GRAPH COMMAND RESULT (already executed; relay it to the user):\n" + result)
        return
    if client.read_session(session) is None and not paths.pending_file(session).is_file():
        return  # this session is not bound: stay out of the way
    if client.service_status(timeout=0.5) is None and client.ensure_service(wait=6.0) is None:
        return
    answer = client.post("/prompt", request(payload, text=text), timeout=8.0)
    emit("UserPromptSubmit", answer.get("context"))


def main():
    if os.environ.get("CG_INTERNAL") == "1":
        return  # a model call of the plugin itself: do not recurse
    try:
        payload = json.load(sys.stdin)
        if not isinstance(payload, dict):
            return
        event = sys.argv[1] if len(sys.argv) > 1 else ""
        if event == "session-start":
            session_start(payload)
        elif event == "prompt":
            prompt(payload)
    except Exception as error:  # never block a session
        if os.environ.get("CG_DEBUG"):
            sys.stderr.write("cg-hook: %s: %s\n" % (type(error).__name__, error))


if __name__ == "__main__":
    main()
