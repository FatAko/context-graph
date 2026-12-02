# Evaluation

The code that produces every number the READMEs and the report quote, the worlds and
sets it measures on, and the results it recorded. Nothing in the plugin knows about any
of this.

```
cd plugin
PYTHONPATH=../eval uv run python -m cgeval <command>
```

| Command | What it does | Models |
| --- | --- | --- |
| `world NAME` | generate a world from its seed and let a stronger model phrase it; refused if the world exists | Sonnet |
| `truth NAME` | write the structured truth through the deterministic write path, then measure | none |
| `pipeline NAME` | say every utterance to the service as a session would, then measure | Haiku |
| `measure RUN` | measure the kept graph of a recorded run again, e.g. `measure acceptance-control`, `measure scale` | none |
| `derive [RUN ...]` | counts, denominators and intervals that recorded results allow | none |
| `documents NAME` | the document layer, on notes made of a world's utterances | none |
| `benefit [SCALE] [MODEL]` | agent benefit benchmark as direct model calls; `SCALE` = number of unrelated statements (reported: 0 and 790) | Haiku (+ agent model) |
| `e2e [TASKS] [MODEL] [--scale N]` | the same tasks in real Claude Code sessions, with and without the plugin; all 48 tasks unless told otherwise | Haiku (+ agent model) |
| `phrasing [--failures] [--final]` | naturally phrased prompts, read through the real read path | none (Sonnet wrote the set) |
| `changes [--failures] [--final]` | changes of mind without cue words, through the real write path; `--generate` writes the set once | Haiku (Sonnet wrote the set) |
| `scale [AGENT] [TOTAL]` | parallel agents fill a graph; latency, parked nodes, conflicts, checks, samples | Haiku |

`NAME` is `dev` or `acceptance` and is always given. `-h` after a command lists its options.

## Records are never written again

A measurement that was reported must stay what it was. Every command settles the file of
its result before it starts, and that is never a file that exists:

- the first run of its kind gets the plain name (`dev-truth.json`, `scale.json`);
- a later run is a control and is stored beside it (`dev-truth-control.json`, then
  `-control-2` ...; for `pipeline`: `NAME-control.json`, `NAME-control-2.json` ...);
- `--label L` names a run - `NAME-pipeline-L.json` - and is refused if that file exists;
- `--no-save` measures and prints only.

`pipeline` and `scale` keep the graph they built under `.work/<name of the result>/`, so that
`measure` can look at it again; what `measure` finds goes to `<run>-remeasured.json`. Every
new result says about itself which command produced it, when, and with which commit
(`run`). `CGEVAL_DIR` sends results and kept graphs of trials somewhere else.

Model answers are cached under `.cache/` and the evaluation never drops one, so a step
can be repeated at no cost. A repeated step is a replay of the same answers, not a second
sample: `llm.cache_hits` in a result says how much of it was replayed, and
`pipeline NAME --fresh` samples every answer anew.

## Worlds

`world.py` builds a fictional project deterministically from a seed: scaffold, ontology and
about 250 statements in the order a team would make them. On purpose it contains

- 22 duplicates (the same fact in other words),
- 18 explicit changes (supersessions),
- 16 contradictions (another value, no change wording),
- 4 things mentioned without their parent (expected: parked as unassigned),
- 16 rules said inside a focused session without naming the node,

plus 60 direct questions and 30 work orders with expected answers.

Two worlds: `dev` ("Lumen", for development and calibration) and `acceptance` ("Harbor",
measured once the calibration was frozen). They differ in every type name, in their
identifier patterns and in a third of their aspect names. They come from the same
generator, though: the same structure, the same numbers of planted cases, the same pools of
values. The acceptance world shows that nothing leans on particular names - not that the
system carries over to a project of another shape.

The stronger model writes the utterances, the cheaper one extracts them, so the extraction
never sees its own wording. One thing it does see: the writing model is told to mark every
planted change with phrases like "from now on", "no longer", "instead" - the phrases the
extraction prompt names as the sign of a change - and to keep every contradiction free of
them. The worlds therefore show that these phrases are found. How changes are recognized
when people word them their own way is what `changes` measures (below).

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

Three measures exist in two definitions. The first is the one the acceptance run was
recorded with and keeps its name; the second is stricter and was added after a review:

| | as recorded | strict |
| --- | --- | --- |
| placement | `placement`: of the nodes that were created | `placement_of_all`: of the nodes the truth expects |
| detected | `findings_detected`: a change if the old statement is superseded and the new one active; a contradiction if the two ever shared a conflict | `findings_detected_strict`: a change only if the old statement gave way to the new one, at once or through statements in between; a contradiction only if its conflict is still open or a person decided it |
| false alarms | `false_alarms`: flagged pairs the truth does not pair at all | `false_alarms_strict`: and pairs it does pair that carry a flag of the wrong kind - a duplicate in a conflict or replaced, a contradiction applied as a replacement, an explicit change left as a conflict |

Every proportion comes with its count, its denominator and a 95 % Wilson interval
(`proportions`). For the work orders there is a second interval that draws whole orders
(`ci95_by_order`): the rules of one order ride on one prompt, so they are not independent
cases. Results also carry `checks` - states the product promises never to leave a graph
in: no open conflict with fewer than two active statements, no statement merged into or
replaced by one on another slot. A command whose graph violates one exits with status 1.

`latency_p95_ms` is the time inside `Reader.read` on a small graph. It is not what a prompt
waits for; see Scale.

## Agent benefit

`benefit.py`: a team states 20 conventions in passing, on three levels (project, component,
sub-component) with overrides and one explicit change. An agent then solves 48 coding tasks
that never mention a rule; its code is checked by machine against the rules that apply where
the task happens. Four conditions: no context, the whole chat log, what ContextGraph injects
(built and read through the production path), and an oracle with exactly the applicable rules.
The rules were written for this benchmark, each as one clear sentence.

`e2e.py` changes nothing but the plugin: every task runs as its own non-interactive Claude
Code session, once in an empty directory and once in a repository that binds the graph through
`.contextgraph.yaml` with the plugin loaded. Hooks, service start, binding, focus and injection
happen as they do for a user; the service's counters are stored with the result as evidence
that every session of the second arm was served. What these sessions are not: each is one
prompt answered with one code block, with every tool switched off; the prompt of both arms
names the place of work, and the repository of the plugin arm carries it as its focus; and
the other arm has no context at all - it is not a session with a notes file. The result says
so itself (`sessions`). The recorded runs used a graph that held the 20 rules and nothing
else; `e2e --scale 790` runs on the larger graph of the benefit benchmark.

## Natural phrasings

`phrasing.py`: 117 prompts in the style of what developers type - polite requests, questions,
statements of need, fragments, in English and German. A stronger model wrote them, knowing
nothing of the estimator's word lists, and labelled each as work, how-to question, question
about a fact, chat or off-topic. They are not prompts that developers typed.

Measured through the read path: a small graph holds two project-wide rules for each activity
a prompt can be labelled with, every prompt is read as the hook reads it, and what counts is
which rules arrive. A work or how-to prompt is right if every rule of its activity arrives.
Of the other prompts, those that get any rule are counted - questions about facts apart from
chat and off-topic prompts. Beside it stands what the activity estimate says on its own
(`estimate_alone`); that weaker measure is all the first results recorded
(`results/phrasing.json`): no graph was read there and no rule injected.

One half is for development. The other is held out: `phrasing` does not open it, `--final`
measures it as numbers only, and every such evaluation is entered in `results/held-out.jsonl`
with its number. The first results had measured it on every run - twice on record - so the
count starts at three.

## Changes of mind without cue words

`changes.py`: 180 utterances about one value that is on record, a third each of

- `change` - somebody reports in passing that the value is another one now, without any of
  the cue phrases. Expected: the old value gives way to the new one.
- `doubt` - somebody believes or half remembers another value and says so with doubt.
  Expected: the old value is not replaced.
- `aside` - somebody uses a cue phrase about something else. Expected: the value is neither
  replaced nor put into a conflict.

A stronger model wrote them; it was given the phrases as words to avoid or to use and never
saw the extraction's prompt, and a pattern holds every utterance to its kind. Each case is
played on a graph of its own through the real write path. Aspects whose newest value always
replaces the older one (status, owner, deadline, priority) are left out. Half of the set is
held out and sealed in its file; `--final` and the ledger work as for the phrasings.

## Documents

`docs.py`: the worlds contain no documents, so this measure makes some out of what is there.
Every node gets one notes document made of the utterances about it, one section per speaker;
each direct question then has one section that holds its answer. Counted is whether the
document that holds it is offered for the question, and whether it is offered with that very
section (the read path offers one section per document) - once with the documents assigned to
their nodes, once assigned to nothing. This is a first measurement of the layer, not its
acceptance: the notes are short, each sentence states one fact, and question and answer were
phrased from the same fact.

## Frozen measurement and control runs

`results/acceptance-pipeline.json` is the acceptance measurement: one run, with the calibration
frozen. Later changes were checked with control runs of the final code, stored apart as
`results/acceptance-control.json` and `results/dev-control.json`. The control on the acceptance
world is not a second acceptance - the world had been looked at by then - and neither control
is a second sample: both replayed cached answers for most utterances
(`llm.cache_hits`).

What was added to the measures later is never written into these files:

- `derive` recomputes from a record what the record allows - counts, denominators, intervals -
  into `<run>-derived.json`. For the strict count of false alarms a record allows only a floor
  (`false_alarms_strict_at_least`): which statement replaced which is not in it.
- `measure RUN` computes everything, the strict definitions included, from the kept graph of
  a run into `<run>-remeasured.json`. The graph of the acceptance run itself no longer exists;
  the graphs of the two control runs do.

## Scale

`scale.py`: eight agents write concurrently through the HTTP service; deterministic filler
brings the graph to 10,500 statements (filler is mass and skips the checker). Reported:

- read latency three ways: the reader alone (`read_ms`, the number the target is about),
  the reader with formatting, and what a prompt really waits for - whole calls of the hook
  process against a real service on the filled graph (`hook`), next to the hook of a session
  that is not bound to any graph and the start of the bare interpreter;
- the share of nodes parked as unassigned. The software template cannot park anything: none
  of its types has a parent rule that its anchor does not satisfy. For this test a task
  therefore belongs to a feature or a bug (`parent_rules_added`); where no type can be parked,
  no share is reported;
- conflicts per 1,000 agent statements, and where they come from: a conflict is the
  checker's if the checker judged one of its pairs incompatible - read from the pairs the
  checker judged, which are kept, not from the journal, which forgets;
- the checks named under Measures;
- 50 placements and 30 conflicts for a human to judge, beside the result under its name.

This test has no known truth and complements the worlds; it does not replace them.

## What is not measured

- The write path on real conversations: every utterance of the worlds states one fact.
- Reading in a session that has a history: questions and work orders are read in a fresh
  session each.
- Documents as teams write them (see Documents), and sessions that use tools (see Agent
  benefit).
- The spread between runs: the acceptance world went through the pipeline once.
- The Vertex route, and any agent model besides Haiku and Sonnet.

## Tests

The evaluation code has a test suite of its own, offline and without a model:

```
cd plugin
uv run pytest ../eval/tests -q
```

It pins every measure on a hand-made world whose numbers can be counted by hand, the
summaries of the benefit benchmark against the recorded rows, the intervals, and the rules
above: no record is written twice, no held-out half is opened without `--final`.
