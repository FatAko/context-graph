---
name: context-graph
description: Bind this session to a context graph and manage it - list or create graphs, set the focus, reload and validate the graph files, show the ontology, unassigned nodes, open conflicts and status.
argument-hint: "[<graph> | new <name> [--template <t>] | focus <id or name>|off | reload | validate | ontology [test] | unassigned | move <node> <parent> | conflicts | status | unbind | help]"
disable-model-invocation: true
---

The ContextGraph plugin has **already executed** `/context-graph $ARGUMENTS` in its hook, before you saw this
message. Its output is part of this turn's context, in a block that starts with
`CONTEXT GRAPH COMMAND RESULT`.

What to do now:

1. Show that result to the user as it is; a plain code block is fine. Do not change ids, numbers or paths, and do
   not pad it with commentary.
2. If the result lists graphs to choose from, tell the user to simply answer with the number or the name, or with
   `new <name>`. The plugin binds the session from that answer on its own - do not try to bind it yourself.
3. If the result reports invalid files or open conflicts, point that out in one sentence. These are the user's to
   fix or decide.
4. If there is no such block in the context, the hook did not run. Say so, and suggest checking that the plugin is
   enabled and that `python3` and `uv` are installed; `/context-graph status` shows the state of the service.

Do not call tools to carry out this command; it is done.

## Working with a bound context graph

These rules hold for the rest of the session once a graph is bound.

**Reading.** Stored rules, decisions and facts that match a prompt arrive with it, in blocks:

- `GLOSSARY` - what the project's terms mean. Authoritative for wording.
- `CONTEXT GRAPH` - statements grouped by the node they belong to. Each line shows kind, aspect, the sentence, and
  its origin `(#id · who · date)`. A more specific node overrides a broader one. `proposed` and `open` entries are
  not decisions. `extracted` entries were structured automatically from what someone said: reliable in substance,
  worth a second look in detail. An entry with `⚠ open conflict` must not be relied on before the user has decided.
- `DOCUMENTS` - sections of stored documents; read them in full with `cg_read_document`.
- `NOTE (not in graph)` - identifiers the prompt names that the graph does not know. Do not guess what they mean.

Only what is new or changed is sent; earlier blocks of this session still hold unless a later block says
`CHANGED`. If you need something that did not arrive, use `cg_search` before assuming or asking.

**Writing.** When the user states something durable - a convention, a decision, a status, an owner, the meaning
of a term - store it with `cg_remember`. Give `node`, `aspect` and `value` explicitly where you can (`cg_ontology`
shows the vocabulary), attach it to the most specific node it is about, and write the statement as one complete
sentence with absolute dates. One-off instructions for the current task, your own guesses and secrets do not
belong in the graph. Your own suggestions are `modality: "proposed"` until the user decides.

**Decisions belong to the user.** Never call `cg_resolve` or `cg_forget` on your own judgement. When statements
conflict, present both and ask.
