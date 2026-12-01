#!/usr/bin/env python3
"""Status line segment: `cg: <graph> › <focus>` for sessions bound to a context graph.

Reads the JSON Claude Code pipes to status line commands and the session's
binding file; it never needs the service. Prints nothing for unbound sessions.

To combine it with a status line you already have, call both from one script:

    input=$(cat); a=$(echo "$input" | your-statusline); b=$(echo "$input" | cg-statusline.py); echo "$a ${b}"
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def main():
    try:
        from contextgraph import client

        payload = json.load(sys.stdin)
        bound = client.read_session(str(payload.get("session_id") or ""))
        if bound:
            focus = bound.get("focus_label") or ""
            sys.stdout.write("cg: %s%s" % (bound["graph"], " › %s" % focus if focus else ""))
    except Exception:
        pass  # a status line must never show a traceback


if __name__ == "__main__":
    main()
