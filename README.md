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
in the [report](paper/contextgraph.pdf) (German).

**Real Claude Code sessions.** 48 coding tasks that never mention a rule; the code is checked by
machine against the conventions a team stated earlier in passing. Same agent (Haiku 5.5), the
only difference is the plugin:

| | rules followed | all rules of a task met |
| --- | --- | --- |
| without the plugin | 56.4 % | 0 % |
| with the plugin | **99.3 %** | 96 % |

**Against the alternatives**, as a direct model call with 810 statements in memory: no context
58.4 %, the whole chat log 99.1 % at about 13,700 tokens per prompt, ContextGraph 99.1 % at
about 640 tokens, an oracle with exactly the applicable rules 99.1 %. A capable model finds the
rules in a long log too; the graph gets there for a twentieth of the tokens, and its cost does
not grow with the size of the memory.

**Acceptance world** - a fictional project with known truth that was never used during
development, pushed through the production pipeline once, with the calibration frozen:

| measure | target | result |
| --- | --- | --- |
| new nodes under the right parent | ≥ 95 % | 100 % |
| slot assignment (pairwise F1) | ≥ 0.90 | 0.961 |
| planted supersessions and contradictions detected | ≥ 90 % | 91.2 % |
| false alarms among the flagged pairs | ≤ 5 % | 11.1 % (missed) |
| direct questions that get the expected statement | ≥ 95 % | 100 % |
| expected rules injected for work orders | ≥ 90 % | 91.2 % |
| injected characters per prompt, median | ≤ 3,000 | 1,447 |
| read latency p95 at 10,500 statements (scale test) | ≤ 50 ms | 26 ms |

Six of seven targets are met; the one that is missed is the bound on false alarms. The four
false alarms go back to two statements the extraction took from side remarks in the utterances;
the report discusses them and the other limits.

**Natural phrasings** - people do not phrase work as tidy instructions. On a held-out set of
prompts as developers really type them (requests, questions, fragments, English and German),
97 % of the work and how-to prompts get the rules of the right activity. The price: 20 % of the
other prompts (chat outside the known vocabulary, off-topic instructions) get rules they do not
need, once per session.

**Scale** - eight agents write 3,000 statements in parallel, filler brings the graph to 10,500:
reading stays at 19 ms (median) and 26 ms (p95), no node is left unassigned. The agents
contradict each other a lot - 220 open conflicts, one per contested slot; about half of a
sample are real contradictions, the other half compatible statements sharing a single-valued
slot.

## Development

```
cd plugin
uv run pytest -q                       # offline, no model, never touches ~/.contextgraph
uv run ruff check src tests bin ../eval
PYTHONPATH=../eval uv run python -m cgeval truth dev      # read path on a world with known truth
```

Requirements: Claude Code 2.1.275 or later, `python3`, [`uv`](https://docs.astral.sh/uv/).
