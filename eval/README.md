# Evaluation

Everything here measures the plugin through its production code paths. Nothing in the plugin
knows about these worlds.

```
cd plugin
PYTHONPATH=../eval uv run python -m cgeval <command>
```

| Command | What it does | Models |
| --- | --- | --- |
| `world NAME` | generate a world from its seed and let a stronger model phrase it; stored under `worlds/` | Sonnet |
| `truth NAME` | write the structured truth through the deterministic write path, then measure | none |
| `pipeline NAME` | say every utterance to the service as a session would, then measure | Haiku |
| `measure NAME` | measure an existing pipeline graph again | none |
| `benefit [SCALE] [MODEL]` | agent benefit benchmark; `SCALE` = number of unrelated statements | Haiku (+ agent model) |
| `e2e [TASKS] [MODEL]` | the same tasks in real Claude Code sessions, with and without the plugin | Haiku (+ agent model) |
| `phrasing [LABEL]` | naturally phrased prompts: is work recognized, and with the right activity? | Sonnet (once) |
| `scale [AGENT] [TOTAL]` | parallel agents fill a graph; latency, unassigned share, conflicts, placement sample | Haiku |

Model answers are cached under `.cache/`, so repeating a step is free and deterministic.
Formulated worlds and results are committed; `.work/` and `.cache/` are not.

## Worlds

`world.py` builds a fictional project deterministically from a seed: scaffold, ontology and
about 250 statements in the order a team would make them. On purpose it contains

- 22 duplicates (the same fact in other words),
- 18 explicit changes (supersessions),
- 16 contradictions (another value, no change wording),
- 4 things mentioned without their parent (expected: parked as unassigned),
- 16 rules said inside a focused session without naming the node,

plus 60 direct questions and 30 work orders with expected answers.

Two worlds, never sharing a theme: `dev` ("Lumen", for development and calibration) and
`acceptance` ("Harbor", measured once the calibration is frozen). They differ in every type
name, in their identifier patterns and in a third of their aspects, so nothing can lean on
particular names.

The stronger model writes the utterances, the cheaper one extracts them - the extraction never
sees its own wording.

## Measures

| Measure | Target |
| --- | --- |
| placement: right parent | ≥ 95 % |
| slot assignment (pairwise F1 on node and aspect) | ≥ 0.90 |
| conflicts and supersessions detected | ≥ 90 % at ≤ 5 % false alarms |
| expected statement injected for direct questions | ≥ 95 % |
| expected rules injected for work orders in focus | ≥ 90 % |
| read latency p95 at 10,000 statements | ≤ 50 ms |
| injected characters per prompt, median | ≤ 3,000 |

`truth` isolates reading (the graph is exactly right by construction); `pipeline` is end to
end and is what counts for acceptance.

## Agent benefit

`benefit.py`: a team states 20 conventions in passing, on three levels (project, component,
sub-component) with overrides and one explicit change. An agent then solves 48 coding tasks
that never mention a rule; its code is checked by machine against the rules that apply where
the task happens. Four conditions: no context, the whole chat log, what ContextGraph injects
(built and read through the production path), and an oracle with exactly the applicable rules.

`e2e.py` changes nothing but the plugin: every task runs as its own non-interactive Claude
Code session, once in an empty directory and once in a repository that binds the graph through
`.contextgraph.yaml` with the plugin loaded. Hooks, service start, binding, focus and injection
happen as they do for a user; the service's counters are stored with the result as evidence
that every session of the second arm was served.

## Natural phrasings

`phrasing.py`: 117 prompts the way developers really type them - polite requests, questions,
statements of need, fragments, in English and German - written by a stronger model that knows
nothing of the estimator's word lists and labelled as work, how-to question, question about a
fact, chat or off-topic. One half is for development; the other is held out and only ever
looked at as a number. Measured: the share of work and how-to prompts that get the rules of
the right activity, and the share of the other prompts that get rules they do not need.

## Frozen measurement and control runs

`results/acceptance-pipeline.json` is the acceptance measurement: one run, with the calibration
frozen. Later changes were checked with control runs of the final code, stored apart as
`results/acceptance-control.json` and `results/dev-control.json`. The control on the acceptance
world is not a second acceptance - the world had been looked at by then.

The commands keep it that way: once `NAME-pipeline.json` exists, `pipeline NAME` and
`measure NAME` store what they measure as `NAME-control.json`.

## Scale

`scale.py`: eight agents write concurrently through the HTTP service; deterministic filler
brings the graph to 10,500 statements (filler is mass and skips the checker). Reported: read
latency, share of unassigned nodes,
conflicts per 1,000 agent statements, and `results/scale-placements.md` - 50 placements for a
human to judge. This test has no known truth and complements the worlds; it does not replace
them.
