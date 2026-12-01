# ContextGraph

A structured project memory for Claude Code. Rules, decisions and facts live in a graph;
every prompt gets only the part of it that matters - found locally, without a model call,
in a few milliseconds.

```
/plugin install context-graph --marketplace FatAko/context-graph
```

Requirements: Claude Code 2.1.275 or later, `python3`, and [`uv`](https://docs.astral.sh/uv/)
(the service runs in an environment that `uv` creates on first start).

## What it does

- **Remembers what a team says.** "We indent with tabs in the importer", "Dana owns billing",
  "from now on releases happen on Tuesdays" - prompts are captured, a small model proposes
  structured statements, and deterministic code decides where they go, whether they repeat,
  replace or contradict what is already there.
- **Gives the agent what applies - and nothing else.** Asked to "add retry handling to the
  importer", the agent receives the coding rules of the importer, of its parent and of the
  project; a more specific rule hides the broader one it overrides. Asked "who owns E-104?", it
  gets that one fact.
- **Never loses anything, never decides for you.** Statements only change status
  (`active`, `superseded`, `rejected`, `merged`). An agent cannot replace what a human stated;
  contradictions become conflicts that a human resolves - one conflict per contested slot,
  however many values compete for it.

## Five minutes to a working graph

```
/context-graph new myproject          create a graph from the software template and bind this session
```

Then just work. Say things like *"in this project we use pnpm, never npm"* in passing; later
sessions get the rule when they do something it applies to. Useful next steps:

```
/context-graph focus importer         statements without a named node go here; its rules come first
/context-graph status                 graph, focus, provider, queue, counters
/context-graph conflicts              what needs your decision
/context-graph ontology               the vocabulary, and free aspects that are candidates for it
```

To bind a repository permanently, commit a `.contextgraph.yaml` at its root:

```yaml
version: 1
graph: myproject
focus: importer                        # optional
scaffold: contextgraph/scaffold.yaml   # optional: share these files through git
ontology: contextgraph/ontology.yaml
guide: contextgraph/guide.md
```

## The files you maintain

Everything a human maintains is YAML or Markdown, free of absolute paths and database ids,
and validated strictly - unknown fields are errors, messages name file, line and field.
If a file is invalid, the last valid state stays active.

```
~/.contextgraph/                 (override with CG_HOME)
  config.yaml                    provider, models, defaults for all graphs
  graphs/<name>/
    settings.yaml                behaviour of this graph
    scaffold.yaml                the few fixed anchor nodes
    ontology.yaml                node types, aspects, edges
    guide.md                     optional prose for the extraction prompt
    data/                        the store; do not edit
```

- **scaffold.yaml** - a handful of anchor nodes (`project`, `components`, `team` ...). The `id` is
  the stable key: rename freely, never reuse.
- **ontology.yaml** - which node types exist and where new nodes of each type go (`anchor`,
  `parents`), which aspects statements can have (`cardinality`, `views`, `applies_to`,
  `protected`), and which edges reference aspects create. The prose (`description`, `use_when`,
  `not_when`, `examples`) is read by the extraction model.
- **settings.yaml** - `capture`, `free_aspects`, `focus_mode`, and the injection limits.

Templates: `software` (default), `team`, `minimal` - choose with `--template`.
JSON Schemas for all files are in `src/contextgraph/config/schemas/`.

## Commands

| Command | Effect |
| --- | --- |
| `/context-graph` | list graphs; answer with a number or name to bind the session |
| `/context-graph <name>` | bind the session to a graph |
| `/context-graph new <name> [--template <t>]` | create a graph from a template |
| `/context-graph focus <id or name>` · `focus off` | set or clear the focus |
| `/context-graph reload` | load and validate the files |
| `/context-graph validate` | check the files without loading; show which nodes would now be placed elsewhere |
| `/context-graph ontology` | show the ontology and free aspects in use |
| `/context-graph ontology test` | run every `examples:` entry through the extraction and compare types |
| `/context-graph unassigned` | list nodes parked without a proper parent |
| `/context-graph move <node> <parent>` | re-hang a node |
| `/context-graph conflicts` | list open conflicts |
| `/context-graph status` | graph, focus, provider, queue, counters |
| `/context-graph unbind` | detach the session |

## Tools for the agent

`cg_search`, `cg_neighborhood`, `cg_remember`, `cg_conflicts`, `cg_resolve`, `cg_forget`,
`cg_ontology`, `cg_read_document`, `cg_write_document`, `cg_status`.
`cg_resolve` and `cg_forget` are for explicit human decisions only.

## The command line

`bin/cg` is on the `PATH` of the Bash tool while the plugin is enabled, and works from any
shell: `cg status`, `cg graphs`, `cg <graph> search "..."`, `cg <graph> remember "..." --aspect
... --value ...` (writes as a human), `cg <graph> conflicts`, `cg <graph> load data.jsonl`,
`cg stop`. Run `cg help` for the rest.

To show `cg: <graph> › <focus>` in the status line, run `cg statusline --install`
(or `cg statusline` to see the setting and add it yourself).

## How it works

```
Claude Code ── hooks, MCP tools ──▶ local service on 127.0.0.1 ──▶ core logic ──▶ GraphStore ──▶ SQLite
                                      │ read path: no model
                                      └ write path and checker: claude -p (subscription or Vertex)
```

- **Reading** recognizes the nodes a prompt names, takes the focus subgraph as candidates,
  fuses full-text and vector ranks, scales them by absolute evidence, adds bonuses for named
  nodes and the focus, routes the rules of the current activity along the chain, drops what a
  more specific node overrides and what the session has already seen. A prompt counts as work
  unless it is recognizably something else - plain acknowledgement, or a question about a
  fact - because people phrase work in more ways than any list of verbs covers.
- **Writing** asks the extraction model for proposals. A claimed change ("from now on ...") is
  judged a second time from the wording alone, without the graph in view, so that a plain
  statement never silently replaces what it contradicts. From there on everything is
  deterministic: node recognition and placement, aspect validation, the slot check
  (duplicate, unclear, supersession, contradiction), edges from reference aspects.
- **Checking** looks at new statements only: same-slot candidates and a few semantically
  similar ones go to a model; whether an incompatibility is a supersession or a contradiction
  is decided by the `revision` flag alone.
- The service accepts requests from `127.0.0.1` only and refuses anything with an `Origin`
  header or without `Content-Type: application/json`. Every nested `claude -p` call runs in
  safe mode with `CG_INTERNAL=1`, so the plugin's hooks never recurse.
- Embeddings come from a local multilingual model (downloaded once, about 240 MB). The
  download runs in the background; until it is done, reading works by full text.

## Development

```
cd plugin
uv run pytest -q              # offline: no network, no model, never touches ~/.contextgraph
uv run ruff check src tests bin
```

The test configuration installs an isolation guard that aborts any test touching the real
home, opening a non-local connection or starting `claude`.
