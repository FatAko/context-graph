# ContextGraph

A structured, focus-guided project memory for Claude Code.

Rules, decisions and facts of a project live in a graph. Every prompt gets only the part that
matters for it - found locally, without a model call, in a few milliseconds. What a team says
in passing is captured; a small model proposes statements, and deterministic code decides
where they belong and whether they repeat, replace or contradict what is already known.

```
/plugin install context-graph --marketplace FatAko/context-graph
```

Then, in any session: `/context-graph new myproject`. The plugin's own
[README](plugin/README.md) explains files, commands and tools.

## Repository

| Path | Content |
| --- | --- |
| [`plugin/`](plugin/) | the Claude Code plugin: hooks, MCP server, skill, command line, the local service and its tests |
| [`eval/`](eval/) | synthetic worlds with known truth, the agent benefit benchmark, the scale test, and all raw results |
| [`paper/`](paper/) | a technical report (German) describing the product and its evaluation |

## Does it help?

Measured, not claimed - method and raw data are in [`eval/`](eval/README.md), the discussion is
in the [report](paper/contextgraph.pdf).

- **Acceptance world** - a fictional project with known truth that was never used during
  development, pushed through the production pipeline once.
- **Agent benefit** - an agent solves coding tasks that never mention a rule; its code is
  checked by machine against the conventions a team stated earlier in passing. Four conditions:
  no context, the whole chat log, ContextGraph, and an oracle.
- **Scale** - parallel agents fill a graph beyond 10,000 statements; read latency is measured
  on the full graph.

## Development

```
cd plugin
uv run pytest -q                       # offline, no model, never touches ~/.contextgraph
uv run ruff check src tests bin ../eval
PYTHONPATH=../eval uv run python -m cgeval truth dev      # read path on a world with known truth
```

Requirements: Claude Code 2.1.275 or later, `python3`, [`uv`](https://docs.astral.sh/uv/).
