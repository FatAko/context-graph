"""Recognition in free text, the extraction prompts, and the background checker (with a scripted model)."""

from __future__ import annotations

import json

import pytest

from contextgraph.checker import Checker
from contextgraph.config.settings import GlobalConfig
from contextgraph.extraction import (
    Context,
    consolidate,
    extract,
    known_nodes,
    parse_answer,
    system_prompt,
    user_prompt,
)
from contextgraph.focus import focus_scope
from contextgraph.llm import route
from contextgraph.model import Document, Node, StatementDraft
from contextgraph.recognition import Recognizer
from contextgraph.writer import Proposal
from helpers import ScriptedLlm

ROUTE = route("subscription", GlobalConfig(), base={})


def say(graph, node, aspect, value, text=None, *, source="extraction", **more):
    path = tuple(node) if isinstance(node, (list, tuple)) else ((node,) if node else ())
    proposal = Proposal(aspect=aspect, value=value, text=text or f"{aspect} is {value}.", node=path, **more)
    return graph.writer.write(proposal, source=source, focus=graph.default_focus())


@pytest.fixture
def world(graph):
    say(graph, "I2 Logistics", "Status", "open", type="initiative")
    say(graph, ["I2", "S2.1A Order import"], "Status (Jira)", "In Progress", type="epic")
    say(graph, ["I2", "S2.2 Billing"], "Status", "planned", type="epic")
    say(graph, "S2.1A", "Owner", "Anna Müller", "Anna Müller owns the order import.")
    say(graph, "OTIF", "Definition", "on time in full", "OTIF means on time in full.", type="term")
    say(graph, "UI", "Definition", "user interface", type="term")
    return graph


def context_for(graph, focus=None):
    focus = focus or graph.default_focus()
    return Context(focus=focus, scope=focus_scope(graph.store, focus), author="fatih")


# --- recognition ----------------------------------------------------------------------


def names(graph, text, focus=None):
    recognizer = Recognizer(graph.store, graph.ontology)
    scope = focus_scope(graph.store, focus) if focus else None
    return [n.id for n in recognizer.recognize(text, scope).nodes]


def test_recognizes_ids_patterns_names_and_aliases(world):
    assert names(world, "What is the status of S2.1A?") == ["s2-1a"]
    assert names(world, "what about s2.1a and the s2-2 epic") == ["s2-1a", "s2-2"]
    assert names(world, "Does Anna Müller have time?") == ["anna-muller"]
    assert names(world, "Frag mal Anna Mueller.") == ["anna-muller"]
    assert names(world, "How is NSP doing?") == ["northstar"]
    assert names(world, "nsp is lowercase here") == []  # short names must match as written
    assert names(world, "Is the UI ready? Our OTIF dropped.") == ["ui", "otif"]
    assert names(world, "the ui is fine") == []
    assert names(world, "Nothing known in here.") == []


def test_longer_matches_win_and_endings_are_tolerated(world):
    world.store.create_node(Node("import", "Import", "term", "glossary"))
    assert names(world, "Explain the S2.1A Order import please") == ["s2-1a"]  # not also the term "Import"
    assert names(world, "How do imports work?") == ["import"]
    world.store.create_node(Node("importer", "Importer", "term", "glossary"))
    assert names(world, "Die Konfiguration des Importers") == ["importer"]


def test_ambiguous_names_need_structure(world):
    for epic in ("s2-1a", "s2-2"):
        world.store.create_node(Node(f"{epic}-tests", "Tests", "story", epic))
    assert names(world, "Are the tests green?") == ["s2-1a-tests", "s2-2-tests"]  # few candidates: all of them
    assert names(world, "Are the tests green?", focus="s2-2") == ["s2-2-tests"]
    assert names(world, "Are the tests of S2.1A green?") == ["s2-1a-tests", "s2-1a"]
    for index in range(3):
        world.store.create_node(Node(f"extra-{index}", f"E{index}", "epic", "i2"))
        world.store.create_node(Node(f"extra-{index}-tests", "Tests", "story", f"extra-{index}"))
    assert names(world, "Are the tests green?") == []  # five nodes of that name: says nothing alone
    assert names(world, "Are the tests of S2.2 green?") == ["s2-2-tests", "s2-2"]


def test_unknown_identifiers_are_reported_once(world):
    recognizer = Recognizer(world.store, world.ontology)
    found = recognizer.recognize("Does ADR-0099 override S2.1A? See CMX-12, ADR-0099 and SHA-256.")
    assert [n.id for n in found.nodes] == ["s2-1a"]
    assert found.unknown == ("ADR-0099", "CMX-12")  # SHA-256 is a technical name, not an identifier
    say(world, None, "Note", "CMX-12", "Ticket CMX-12 tracks the migration.")
    world.store.put_document(Document("ADR-0099", "ADR 99", "text"), [("", "text")])
    assert recognizer.recognize("ADR-0099 and CMX-12").unknown == ()


def test_deepest_drops_ancestors(world):
    recognizer = Recognizer(world.store, world.ontology)
    nodes = recognizer.recognize("In Northstar, initiative I2 contains S2.1A.").nodes
    assert [n.id for n in nodes] == ["northstar", "i2", "s2-1a"]
    assert [n.id for n in recognizer.deepest(nodes)] == ["s2-1a"]


# --- extraction prompts ----------------------------------------------------------------


def test_system_prompt_carries_types_aspects_and_guide(world):
    prompt = system_prompt(world.ontology, "Stories are always named after their ticket.")
    assert "- epic: Larger work package with a plan ID, runs weeks to months. Lives below: initiative. Identifier pattern: S\\d+" in prompt
    assert "    Use when: It has a plan ID like S2.1A or is explicitly called an epic." in prompt
    assert "    Not when: Tickets with a ticket number but no plan ID are stories." in prompt
    assert '    Example: "We\'re starting the epic order import (S2.1A)."' in prompt
    assert "- project:" not in prompt and "- area:" not in prompt  # scaffold-only types cannot be created
    assert '- Status (views: Jira, Plan; written like "Status (Jira)") - single, status; for initiative, epic, story: Lifecycle state.' in prompt
    assert "- Owner - single, -> node (person): Responsible person." in prompt
    assert "- Budget" not in prompt
    assert "Never emit statements for these aspects, humans maintain them: Budget." in prompt
    assert "GUIDE (how this team models things)\nStories are always named after their ticket." in prompt
    assert '"rule", "decision", "fact", "preference"' in prompt and "    versioning: Commits, branches" in prompt
    assert prompt.endswith("Respond with [] if the utterance contains no durable statement.")
    assert "GUIDE" not in system_prompt(world.ontology)


def test_user_prompt_carries_focus_known_nodes_and_values(world):
    prompt = user_prompt(world, "Anna Müller hands S2.2 over to Ben.", context_for(world, "s2-1a"))
    assert "CURRENT FOCUS: Northstar Platform › Initiatives › I2 Logistics › S2.1A Order import (id: s2-1a, type: epic)" in prompt
    assert "- s2-2 | epic | Northstar Platform › Initiatives › I2 Logistics › S2.2 Billing (also: S2.2)" in prompt
    assert "- anna-muller | person | Northstar Platform › Team › Anna Müller" in prompt
    assert "- s2-1a · Status (Jira): In Progress" in prompt and "- s2-1a · Owner: Anna Müller" in prompt
    assert prompt.endswith("UTTERANCE (by fatih):\nAnna Müller hands S2.2 over to Ben.")
    known = [n.id for n in known_nodes(world, "Anna Müller hands S2.2 over to Ben.", context_for(world, "s2-1a"))]
    assert known[:2] == ["anna-muller", "s2-2"]  # mentioned nodes come first
    assert {"s2-1a", "i2", "initiatives", "northstar", "team"} <= set(known) and "global" not in known


def test_user_prompt_without_a_real_focus(world):
    world.store.create_node(Node("second", "Second", "project", "global"))
    prompt = user_prompt(world, "hello there", context_for(world, "global"))
    assert prompt.startswith("CURRENT FOCUS: none")


def test_long_utterances_are_cut(world):
    prompt = user_prompt(world, "x" * 10_000, context_for(world))
    assert len(prompt.split("UTTERANCE (by fatih):\n")[1]) == 6000


def test_parse_answer_drops_unusable_items():
    result = parse_answer([{"node": "x", "aspect": "A", "value": "v"}, {"aspect": "A"}, "nonsense"])
    assert [p.aspect for p in result.proposals] == ["A"]
    assert result.dropped == ["missing value", "a statement must be a JSON object"]
    assert len(parse_answer({"statements": [{"aspect": "A", "value": "v"}]}).proposals) == 1
    assert len(parse_answer({"aspect": "A", "value": "v"}).proposals) == 1
    assert parse_answer("oops").dropped == ["expected a list, got str"]
    assert parse_answer([]).proposals == []


def test_one_utterance_sets_one_value_per_single_slot(world):
    def proposal(aspect, value, text, node=("S2.1A",), **more):
        return Proposal(aspect=aspect, value=value, text=text, node=node, **more)

    split = [
        proposal("Indentation", "4 spaces", "Indent with 4 spaces."),
        proposal("indentation", "no tabs", "Tabs are not allowed.", revision=True),
        proposal("Indentation", "4 spaces", "Indent with four spaces."),
        proposal("Forbidden Library", "lodash", "No lodash."),
        proposal("Forbidden Library", "moment", "No moment."),
        proposal("Indentation", "2 spaces", "Elsewhere two spaces.", node=("S2.2",)),
        proposal("Owner", "Anna", "Anna owns it."),
        proposal("Owner", "Ben", "Ben owns it."),
        proposal("Cache Layer", "Redis", "Redis."),
        proposal("Cache Layer", "Memcached", "Memcached."),
    ]
    merged = consolidate(split, world.ontology)
    assert [(p.node, p.aspect, p.value) for p in merged] == [
        (("S2.1A",), "Indentation", "4 spaces; no tabs"),
        (("S2.1A",), "Forbidden Library", "lodash"),
        (("S2.1A",), "Forbidden Library", "moment"),
        (("S2.2",), "Indentation", "2 spaces"),
        (("S2.1A",), "Owner", "Anna"),  # references are left alone: the slot check deals with them
        (("S2.1A",), "Owner", "Ben"),
        (("S2.1A",), "Cache Layer", "Redis"),  # unknown aspects count as multi-valued
        (("S2.1A",), "Cache Layer", "Memcached"),
    ]
    assert merged[0].text == "Indent with 4 spaces. Tabs are not allowed." and merged[0].revision


def test_extract_and_write_end_to_end(world, tmp_path):
    answer = [
        {
            "node": ["I2", "S2.3 Returns"],
            "type": "epic",
            "aspect": "Owner",
            "value": "Ben",
            "kind": "fact",
            "modality": "valid",
            "activity": "organization",
            "revision": True,
            "text": "Ben owns the epic S2.3 Returns.",
        }
    ]
    llm = ScriptedLlm(lambda prompt, system: "```json\n" + json.dumps(answer) + "\n```", tmp_path)
    context = context_for(world)
    extraction = extract(world, "Ben takes the new returns epic S2.3 under I2.", context, llm, ROUTE)
    command, prompt, environment = llm.seen[0]
    assert command[command.index("--model") + 1] == "claude-haiku-5-5" and environment["CG_INTERNAL"] == "1"
    assert "UTTERANCE (by fatih):\nBen takes the new returns epic S2.3 under I2." in prompt
    result = world.writer.write(extraction.proposals[0], source="extraction", focus=context.focus, author="fatih")
    assert result.outcome == "stored" and result.node.parent == "i2" and result.node.id == "s2-3"
    assert [n.id for n in result.created_nodes] == ["s2-3", "ben"]
    assert [(e.type, e.target) for e in world.store.edges_of(["s2-3"])] == [("OWNED_BY", "ben")]


def two_answers(extraction, check):
    """A scripted model that tells the extraction call from the check of claimed changes.
    ``check`` is the raw text of its second answer."""
    return lambda prompt, system: check if "does its WORDING say" in system else json.dumps(extraction)


CLAIMS = [
    {"node": "S2.1A", "aspect": "Indentation", "value": "2 spaces", "kind": "rule", "revision": True, "text": "S2.1A uses 2 spaces."},
    {"node": "S2.1A", "aspect": "Status (Jira)", "value": "Done", "kind": "fact", "revision": True, "text": "S2.1A is done in Jira."},
    {"node": "S2.1A", "aspect": "Forbidden Library", "value": "moment", "kind": "rule", "text": "S2.1A must not use moment."},
]


def test_a_claimed_change_is_judged_again_without_the_graph_in_view(world, tmp_path):
    rule = say(world, "S2.1A", "Indentation", "4 spaces", "The order import is indented with 4 spaces.", source="human").statement
    llm = ScriptedLlm(two_answers(CLAIMS, "[false]"), tmp_path)
    extraction = extract(world, "The order import uses 2 spaces and is done in Jira.", context_for(world), llm, ROUTE)
    assert [p.revision for p in extraction.proposals] == [False, True, False]  # a status is state: always a change
    _, prompt, _ = llm.seen[1]
    assert prompt == "MESSAGE\nThe order import uses 2 spaces and is done in Jira.\n\nSTATEMENTS\n1. Indentation: 2 spaces"
    # What should be a conflict stays a conflict instead of silently replacing the rule.
    result = world.writer.write(extraction.proposals[0], source="human", focus=None, author="fatih")
    assert result.outcome == "conflict" and world.store.get_statement(rule.id).active


def test_a_confirmed_change_stands(world, tmp_path):
    rule = say(world, "S2.1A", "Indentation", "4 spaces", "The order import is indented with 4 spaces.", source="human").statement
    llm = ScriptedLlm(two_answers(CLAIMS, "[true]"), tmp_path)
    extraction = extract(world, "From now on the order import uses 2 spaces.", context_for(world), llm, ROUTE)
    assert [p.revision for p in extraction.proposals] == [True, True, False]
    result = world.writer.write(extraction.proposals[0], source="human", focus=None, author="fatih")
    assert result.outcome == "superseded" and world.store.get_statement(rule.id).status == "superseded"


@pytest.mark.parametrize("check", ['["yes"]', "[true, true]", '{"changes": true}', '"true"', "[1]", "I would say so."])
def test_a_change_needs_a_clear_yes(world, tmp_path, check):
    llm = ScriptedLlm(two_answers(CLAIMS, check), tmp_path)
    extraction = extract(world, "The order import uses 2 spaces.", context_for(world), llm, ROUTE)
    assert [p.revision for p in extraction.proposals] == [False, True, False]
    assert len(extraction.proposals) == 3  # nothing is lost over it


def test_no_second_question_without_a_claimed_change(world, tmp_path):
    llm = ScriptedLlm(two_answers(CLAIMS[1:], "[true]"), tmp_path)
    extract(world, "The order import is done in Jira and must not use moment.", context_for(world), llm, ROUTE)
    assert len(llm.seen) == 1


# --- checker ---------------------------------------------------------------------------


def verdicts(*relations):
    return lambda prompt, system: json.dumps([{"nr": i, "relation": r} for i, r in enumerate(relations, 1)])


def drain(graph):
    """Forget the checks queued by the fixture writes."""
    for statement_id in graph.store.pending_checks(1000):
        graph.store.finish_check(statement_id)


def test_checker_asks_nothing_without_candidates(world, tmp_path):
    llm = ScriptedLlm(verdicts(), tmp_path)
    report = Checker(world, llm).run(ROUTE, limit=50)
    assert report.checked == 6 and report.llm_calls == 0 and llm.seen == []
    assert world.store.pending_checks() == []


def test_unclear_values_on_one_slot_go_to_the_model(world, tmp_path):
    drain(world)
    first = say(world, None, "Indentation", "4 spaces").statement
    second = say(world, None, "Indentation", "4 spaces in Python", "From now on 4 spaces in Python.", revision=True).statement
    llm = ScriptedLlm(verdicts("supersedes"), tmp_path)
    report = Checker(world, llm).run(ROUTE)
    assert (report.llm_calls, report.superseded) == (1, 1)
    assert world.store.get_statement(first.id).status == "superseded"
    prompt = llm.prompts[0]
    assert prompt.startswith("NEW STATEMENT:\n[Scope: Northstar Platform | Aspect: Indentation | Value: 4 spaces in Python | by extraction]")
    assert "OLDER STATEMENTS:\n1. [Scope: Northstar Platform | Aspect: Indentation | Value: 4 spaces | by extraction]" in prompt
    assert world.store.checked_pairs(second.id) == {first.id}
    assert Checker(world, llm).run(ROUTE).checked == 0 and len(llm.seen) == 1  # the pair is never judged twice


def test_revision_flag_decides_between_supersession_and_contradiction(world, tmp_path):
    drain(world)
    first = say(world, None, "Indentation", "4 spaces").statement
    second = say(world, None, "Indentation", "4 spaces in Python").statement  # no revision
    # The model says "supersedes"; without the revision flag it is a contradiction all the same.
    report = Checker(world, ScriptedLlm(verdicts("supersedes"), tmp_path)).run(ROUTE)
    assert (report.superseded, report.conflicts) == (0, 1)
    conflict = world.store.list_conflicts()[0]
    assert conflict.kind == "contradiction" and conflict.statements == (first.id, second.id)
    assert world.store.get_statement(first.id).active and world.store.get_statement(second.id).active


def test_the_checker_adds_to_the_conflict_of_a_slot(world, tmp_path):
    drain(world)
    first = say(world, None, "Indentation", "4 spaces").statement
    second = say(world, None, "Indentation", "4 spaces in Python").statement
    Checker(world, ScriptedLlm(verdicts("contradiction"), tmp_path / "a")).run(ROUTE)
    third = say(world, None, "Indentation", "4 spaces in Python and Go").statement  # contains both older values
    assert world.store.list_conflicts()[0].statements == (first.id, second.id)
    report = Checker(world, ScriptedLlm(verdicts("contradiction", "contradiction"), tmp_path / "b")).run(ROUTE)
    assert report.conflicts >= 1
    assert [c.statements for c in world.store.list_conflicts()] == [(first.id, second.id, third.id)]


def test_paraphrased_duplicate_on_a_multi_slot_is_merged(world, tmp_path):
    drain(world)
    first = say(world, None, "Forbidden Library", "lodash", "Never use the lodash library.").statement
    second = say(world, None, "Forbidden Library", "lodash library", "The lodash library must never be used.").statement
    third = say(world, None, "Forbidden Library", "moment", "moment.js is banned.").statement
    llm = ScriptedLlm(verdicts("duplicate"), tmp_path)
    report = Checker(world, llm).run(ROUTE)
    assert report.merged == 1 and report.llm_calls == 1  # "moment" reads unlike the others: no call
    merged = world.store.get_statement(second.id)
    assert (merged.status, merged.replaced_by) == ("merged", first.id)
    assert world.store.get_statement(third.id).active


def test_human_beats_agent_in_the_checker_too(world, tmp_path):
    drain(world)
    human = say(world, None, "Indentation", "4 spaces", source="human").statement
    agent = say(world, None, "Indentation", "4 spaces in Python", source="agent", revision=True).statement
    report = Checker(world, ScriptedLlm(verdicts("supersedes"), tmp_path)).run(ROUTE)
    assert (report.superseded, report.conflicts) == (0, 1)
    assert world.store.list_conflicts()[0].kind == "supersession"
    assert world.store.get_statement(human.id).active and world.store.get_statement(agent.id).active

    drain(world)
    other = say(world, "I2", "Indentation", "2 spaces", source="human").statement
    weak = say(world, "I2", "Indentation", "2 spaces wide tabs", source="agent").statement
    report = Checker(world, ScriptedLlm(verdicts("contradiction"), tmp_path / "b")).run(ROUTE)
    assert report.rejected == 1 and world.store.get_statement(weak.id).status == "rejected"
    assert world.store.get_statement(other.id).active


def test_similar_statements_elsewhere_are_candidates_but_never_auto_replaced(world, tmp_path):
    drain(world)
    first = say(world, "S2.1A", "Deploy Rule", "deploy only on tuesdays", "Deploys happen only on Tuesdays.").statement
    second = say(
        world, "S2.2", "Release Rule", "deploy only on tuesdays", "Deploys happen only on Tuesdays for billing.", revision=True
    ).statement
    llm = ScriptedLlm(verdicts("supersedes"), tmp_path)
    checker = Checker(world, llm)
    assert [s.id for s in checker.candidates(second)] == [first.id]
    report = checker.run(ROUTE)
    assert (report.superseded, report.conflicts) == (0, 1)  # another node: a human decides
    assert world.store.get_statement(first.id).active
    duplicate_llm = ScriptedLlm(verdicts("duplicate"), tmp_path / "dup")
    third = say(world, "S2.2", "Launch Rule", "deploy only on tuesdays", "Deploys happen only on Tuesdays.").statement
    Checker(world, duplicate_llm).run(ROUTE)
    assert world.store.get_statement(third.id).active  # the same rule in two places is not redundant


def test_same_aspect_along_the_hierarchy_is_a_specialization_not_a_candidate(world, tmp_path):
    drain(world)
    say(world, None, "Indentation", "2 spaces", "Indentation is two spaces.")
    special = say(world, "S2.1A", "Indentation", "4 spaces", "Indentation is four spaces.").statement
    sibling = say(world, "S2.2", "Indentation", "4 spaces", "Indentation is four spaces.").statement
    checker = Checker(world, ScriptedLlm(verdicts("independent"), tmp_path))
    assert checker.candidates(special) == []  # the project-wide rule is an ancestor's: by design
    assert [s.id for s in checker.candidates(sibling)] == [special.id]  # a sibling is not


def test_the_hierarchy_exemption_compares_aspects_the_way_the_store_does(world, tmp_path):
    drain(world)
    sentence = "Lines are at most 100 characters long."  # the same sentence twice: only the exemption keeps them apart
    vector = world.embedder.embed([sentence])[0]
    world.store.add_statement(StatementDraft(node="northstar", aspect="Line-Length", value="100", text=sentence, cardinality="single"), vector)
    special = world.store.add_statement(StatementDraft(node="s2-1a", aspect="Line Length", value="120", text=sentence, cardinality="single"), vector)
    assert Checker(world, ScriptedLlm(verdicts("independent"), tmp_path)).candidates(special) == []


def test_inactive_statements_and_model_outages(world, tmp_path):
    drain(world)
    first = say(world, None, "Indentation", "4 spaces").statement
    second = say(world, None, "Indentation", "4 spaces in Python").statement
    world.store.set_status(second.id, "rejected")

    def broken(prompt, system):
        raise AssertionError("must not be called")

    report = Checker(world, ScriptedLlm(broken, tmp_path)).run(ROUTE)
    assert report.checked == 2 and report.llm_calls == 0 and world.store.pending_checks() == []

    third = say(world, None, "Indentation", "4 spaces in Go").statement
    from contextgraph.llm import Llm

    down = Llm(runner=lambda *args: (1, "", "offline"), cache_dir=tmp_path / "down", sleep=lambda s: None)
    report = Checker(world, down).run(ROUTE)
    assert report.errors == [f"#{third.id}: exit code 1: offline"]
    assert world.store.pending_checks() == [third.id]  # kept for the next run
    assert world.store.get_statement(first.id).active


def test_garbled_verdicts_mean_independent(world, tmp_path):
    drain(world)
    first = say(world, None, "Indentation", "4 spaces").statement
    say(world, None, "Indentation", "4 spaces in Python")
    llm = ScriptedLlm(lambda p, s: '[{"nr": "one", "relation": "duplicate"}, {"nr": 7, "relation": "duplicate"}, "x"]', tmp_path)
    report = Checker(world, llm).run(ROUTE)
    assert report.merged == 0 and world.store.get_statement(first.id).active
