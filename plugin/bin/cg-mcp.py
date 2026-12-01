#!/usr/bin/env python3
"""MCP server of the ContextGraph plugin (stdio). See contextgraph/mcp_stdio.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from contextgraph.mcp_stdio import serve

if __name__ == "__main__":
    serve()
