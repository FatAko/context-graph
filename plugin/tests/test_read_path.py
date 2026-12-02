"""The read path: candidates, ranking, inheritance, deduplication, cutting, formatting. No model."""

from __future__ import annotations

import time

import pytest

from contextgraph import paths
from contextgraph.activity import GENERAL_SHARE, IMPLIED, ActivityEstimator
from contextgraph.config.settings import Behavior
from contextgraph.constants import SOURCE_WEIGHT
from contextgraph.documents import read_document, split_markdown, write_document
from contextgraph.embedding import HashEmbedder
from contextgraph.errors import Invalid, NotFound
from contextgraph.formatting import format_conflicts, format_reading
from contextgraph.graph import Graph
from contextgraph.model import Hit, StatementDraft
from contextgraph.reader import Reader, SessionMemory, Tuning, fuse
from contextgraph.store import SQLiteStore
from contextgraph.writer import Proposal
from helpers import SETTINGS, edit, write_graph


def say(graph, node, aspect, value, text, *, source="human", **more):
    path = tuple(node) if isinstance(node, (list, tuple)) else ((node,) if node else ())
    proposal = Proposal(aspect=aspect, value=value, text=text, node=path, **more)
    result = graph.writer.write(proposal, source=source, focus=graph.default_focus(), author="fatih")
    assert result.statement is not None, result.reason
    return result.statement


@pytest.fixture
def world(graph):
    """A small project with rules on three levels, state, a glossary term and two epics."""
    g = graph
    ids = {
        "german": say(g, "global", "Answer Language", "German", "Always answer in German.", kind="rule"),
        "indent2": say(g, None, "Indentation", "2 spaces", "Indent code with 2 spaces.", kind="rule", activity="code"),
        "lodash": say(g, None, "Forbidden Library", "lodash", "Never use lodash in code.", kind="rule", activity="code"),
        "commits": say(g, None, "Commit Format", "conventional", "Commit messages follow Conventional Commits.", kind="rule", activity="versioning"),
        "pytest": say(g, None, "Test Framework", "pytest", "Tests are written with pytest.", kind="rule", activity="test"),
        "i2": say(g, "I2 Logistics", "Status", "open", "Initiative I2 Logistics is open.", type="initiative", activity="organization"),
        "status": say(g, ["I2", "S2.1A Order import"], "Status (Jira)", "In Progress", "The order import epic is in progress.", type="epic", activity="organization"),
        "indent4": say(g, "S2.1A", "Indentation", "4 spaces", "Indent code with 4 spaces in the order import.", kind="rule", activity="code"),
        "owner": say(g, "S2.1A", "Owner", "Anna", "Anna owns the order import epic.", activity="organization"),
        "billing": say(g, ["I2", "S2.2 Billing"], "Status", "planned", "The billing epic is planned.", type="epic", activity="organization"),
        "ben": say(g, "S2.2", "Owner", "Ben", "Ben owns the billing epic.", activity="organization"),
        "otif": say(g, "OTIF", "Definition", "on time in full", "OTIF means on time in full.", type="term"),
    }
    g.ids = {name: statement.id for name, statement in ids.items()}
    return g


def read(graph, text, **kwargs):
    return Reader(graph).read(text, **kwargs)


def store_directly(graph, node, aspect, value, text, **more):
    """A statement as an earlier ontology or another spelling left it in the store."""
    draft = StatementDraft(node=node, aspect=aspect, value=value, value_key=value, text=text, source="human", **more)
    return graph.store.add_statement(draft, graph.embedder.embed([text])[0])


def strongest(intent):
    """The activity a prompt is mostly about."""
    return max(intent.weights, key=intent.weights.get)


def shown(graph, reading):
    names = {statement_id: name for name, statement_id in graph.ids.items()}
    return [names.get(s.statement.id, s.statement.id) for s in reading.statements]


# --- direct questions -------------------------------------------------------------------


def test_direct_question_finds_the_statement_on_the_named_node(world):
    reading = read(world, "Who owns S2.1A?")
    assert shown(world, reading)[0] == "owner"
    assert [n.id for n in reading.mentioned] == ["s2-1a"]
    top = reading.statements[0]
    assert top.relevance >= 0.9 and top.signals["mention"] == 0.30 and top.signals["lexical"] == 1.0
    assert "ben" not in shown(world, reading)  # the other epic's owner is not what was asked


def test_question_without_a_named_node_is_found_by_text(world):
    reading = read(world, "Which test framework do we use?")
    assert shown(world, reading)[0] == "pytest"


def test_unrelated_prompt_injects_nothing(world):
    for prompt in ("thanks, looks great", "ok", "what a lovely sunny afternoon"):
        reading = read(world, prompt)
        assert reading.statements == [] and reading.empty, prompt
        assert format_reading(world, reading) == ""


# --- work orders ------------------------------------------------------------------------


def test_work_order_gets_the_rules_of_its_activity_along_the_chain(world):
    reading = read(world, "Implement the CSV parser for uploaded files.", focus="s2-1a")
    assert reading.intent.work_order and strongest(reading.intent) == "code"
    found = shown(world, reading)
    assert found[:2] == ["indent4", "lodash"]  # the nearest rule first
    assert "indent2" not in found  # overridden by the more specific rule on the epic
    assert "german" in found  # a general rule from the very top still applies
    assert not {"commits", "pytest", "status", "owner"} & set(found)  # other activities, plain facts


def test_inherited_rule_applies_where_nothing_more_specific_exists(world):
    found = shown(world, read(world, "Implement the invoice export.", focus="s2-2"))
    assert "indent2" in found and "indent4" not in found


def test_an_applicable_rule_passes_the_default_threshold_whatever_its_source_and_depth(world):
    # By construction: the weakest share, from the least trusted source, at any depth ...
    tuning = Tuning()
    shares = [GENERAL_SHARE, *(share for implied in IMPLIED.values() for share in implied.values())]
    assert min(SOURCE_WEIGHT.values()) * tuning.activity * min(shares) * tuning.chain_floor >= Behavior().min_relevance
    assert tuning.chain_decay * 20 > 1 - tuning.chain_floor  # the floor is what holds in a deep tree
    # ... and in the tree: rules that only come along (a general one, a code rule for a test
    # task), taken from a chat, as far above the place of work as this project allows.
    header = say(world, "global", "Header", "SPDX line", "Every file starts with an SPDX line.", kind="rule", source="extraction")
    naming = say(world, None, "Naming", "snake_case", "Functions are snake_case.", kind="rule", activity="code", source="extraction")
    story = say(world, ["S2.1A", "Upload progress bar"], "Status", "open", "The progress bar is open.", type="story").node
    assert len(world.store.ancestors(story)) == 5
    reading = read(world, "Write unit tests for the upload of large files.", focus=story)
    assert reading.intent.weights == {"test": 1.0, "code": 0.65}
    scores = {s.statement.id: s.signals for s in reading.statements}
    assert header.id in scores and naming.id in scores
    assert scores[header.id]["text"] == scores[naming.id]["text"] == 0.0  # nothing but the routing carries them


def test_activity_follows_the_prompt(world):
    assert shown(world, read(world, "Commit the changes."))[0] == "commits"
    assert shown(world, read(world, "Write unit tests for the parser."))[0] == "pytest"


def test_named_node_is_the_place_of_work_without_a_focus(world):
    found = shown(world, read(world, "Refactor the upload handler in S2.1A."))
    assert "indent4" in found and "indent2" not in found


def test_overridden_rule_does_not_return_through_text_search(world):
    reading = read(world, "How do we indent code with spaces?", focus="s2-1a")
    assert "indent4" in shown(world, reading) and "indent2" not in shown(world, reading)
    assert "indent2" in shown(world, read(world, "How do we indent code with spaces?"))  # no focus: both exist
    assert "indent2" in shown(world, read(world, "How do we indent code with spaces?", focus="s2-2"))


def test_override_compares_aspects_the_way_the_store_does(world):
    rule = {"kind": "rule", "activity": "code", "cardinality": "single"}
    broad = store_directly(world, "northstar", "Line-Length", "100", "Lines are at most 100 characters long.", **rule)
    narrow = store_directly(world, "s2-1a", "Line Length", "120", "Lines are at most 120 characters long in the order import.", **rule)
    found = shown(world, read(world, "Refactor the upload handler in S2.1A."))
    assert narrow.id in found and broad.id not in found


def test_an_aspect_declared_later_overrides_like_any_single_valued_aspect(world):
    rule = {"kind": "rule", "activity": "code"}
    broad = say(world, None, "Line Length", "100", "Lines are at most 100 characters long.", **rule)
    narrow = say(world, "S2.1A", "Line Length", "120", "Lines are at most 120 characters long in the order import.", **rule)
    assert broad.free_aspect and broad.cardinality == "multi"
    assert {broad.id, narrow.id} <= set(shown(world, read(world, "Refactor the upload handler in S2.1A.")))  # multi: both hold
    edit(
        paths.graph_dir("northstar") / "ontology.yaml",
        "  Forbidden Library:",
        "  Line Length:\n    description: Longest line allowed.\n    cardinality: single\n  Forbidden Library:",
    )
    world.reload()
    found = shown(world, read(world, "Refactor the upload handler in S2.1A."))
    assert narrow.id in found and broad.id not in found


# --- focus ------------------------------------------------------------------------------


def test_soft_focus_still_finds_what_the_prompt_names(world):
    reading = read(world, "Who owns S2.1A?", focus="s2-2")
    assert shown(world, reading)[0] == "owner" and reading.explicit_focus


def test_hard_focus_hides_everything_outside(cg_home):
    write_graph(settings=SETTINGS.replace("focus_mode: soft", "focus_mode: hard"))
    graph = Graph.open("northstar", embedder=HashEmbedder(), store=SQLiteStore(":memory:"))
    say(graph, "I2 Logistics", "Status", "open", "Initiative I2 is open.", type="initiative")
    say(graph, ["I2", "S2.1A Order import"], "Owner", "Anna", "Anna owns the order import epic.", type="epic")
    mine = say(graph, ["I2", "S2.2 Billing"], "Owner", "Ben", "Ben owns the billing epic.", type="epic")
    reading = Reader(graph).read("Who owns S2.1A and who owns S2.2?", focus="s2-2")
    assert [s.statement.id for s in reading.statements] == [mine.id]
    assert [n.id for n in reading.mentioned] == ["s2-2"]
    graph.close()


def test_focus_gives_a_bonus_only_when_set(world):
    with_focus = read(world, "Who owns the epic?", focus="s2-2")
    assert shown(world, with_focus)[0] == "ben" and with_focus.statements[0].signals["focus"] == 0.10
    without = read(world, "Who owns the epic?")
    assert "focus" not in without.statements[0].signals


def test_unknown_focus_falls_back_to_the_default(world):
    reading = read(world, "Who owns S2.1A?", focus="does-not-exist")
    assert not reading.explicit_focus and reading.focus.focus == "northstar"


# --- deduplication and change -----------------------------------------------------------


def test_session_is_not_told_twice_but_search_is(world):
    memory = SessionMemory()
    first = read(world, "Who owns S2.1A?", memory=memory)
    again = read(world, "Who owns S2.1A?", memory=memory)
    assert "owner" in shown(world, first) and "owner" not in shown(world, again)
    assert "owner" in shown(world, read(world, "Who owns S2.1A?"))  # cg_search: no memory
    memory.clear()  # e.g. after the session's context was compacted
    assert "owner" in shown(world, read(world, "Who owns S2.1A?", memory=memory))


def test_a_statement_that_changed_comes_again(world):
    memory = SessionMemory()
    read(world, "Who owns S2.1A?", memory=memory)
    new = say(world, "S2.1A", "Owner", "Cleo", "Cleo now owns the order import epic.", revision=True)
    reading = read(world, "ok", memory=memory)
    assert reading.statements == []
    assert [(old.id, current.id) for old, current in reading.updates] == [(world.ids["owner"], new.id)]
    text = format_reading(world, reading)
    assert "CHANGED since it was shown earlier in this session:" in text
    assert f"- #{world.ids['owner']} no longer holds; now: [fact · Owner] Cleo now owns the order import epic." in text
    assert read(world, "ok", memory=memory).empty  # reported once
    assert read(world, "Who owns S2.1A?", memory=memory).statements == []  # and the new one counts as seen


def test_withdrawn_and_merged_statements(world):
    memory = SessionMemory()
    read(world, "Who owns S2.1A?", memory=memory)
    world.writer.forget(world.ids["owner"])
    reading = read(world, "ok", memory=memory)
    assert reading.updates[0][1] is None
    assert f"- #{world.ids['owner']} was withdrawn and no longer holds: Anna owns the order import epic." in format_reading(world, reading)

    memory = SessionMemory()
    read(world, "Which test framework do we use?", memory=memory)
    world.store.set_status(world.ids["pytest"], "merged", replaced_by=world.ids["lodash"])
    assert read(world, "ok", memory=memory).updates == []  # merged says the same: nothing to report


def test_replacement_shown_in_the_same_turn_is_referenced(world):
    memory = SessionMemory()
    read(world, "Who owns S2.1A?", memory=memory)
    new = say(world, "S2.1A", "Owner", "Cleo", "Cleo now owns the order import epic.", revision=True)
    text = format_reading(world, read(world, "Who owns S2.1A now?", memory=memory))
    assert f"- #{world.ids['owner']} no longer holds; #{new.id} above replaces it." in text


def test_conflict_warning_and_reshow_when_a_conflict_opens(world):
    memory = SessionMemory()
    read(world, "Who owns S2.1A?", memory=memory)
    rival = say(world, "S2.1A", "Owner", "Dora", "Dora owns the order import epic.")
    conflict = world.store.list_conflicts()[0]
    reading = read(world, "Who owns S2.1A?", memory=memory)
    assert set(shown(world, reading)) >= {"owner", rival.id}  # shown again: now it carries a warning
    text = format_reading(world, reading)
    assert text.count(f"⚠ open conflict C{conflict.id}: ask the user before relying on this") == 2


# --- cutting ----------------------------------------------------------------------------


def test_max_statements_and_min_relevance(world):
    everything = read(world, "Implement the CSV parser.", focus="s2-1a", min_relevance=0.0, limit=50)
    assert len(everything.statements) > 3
    limited = read(world, "Implement the CSV parser.", focus="s2-1a", limit=2)
    assert shown(world, limited) == ["indent4", "lodash"]
    strict = read(world, "Implement the CSV parser.", focus="s2-1a", min_relevance=0.95)
    assert shown(world, strict) == ["indent4"]  # each step up the chain costs a rule a little
    relevances = [s.relevance for s in everything.statements]
    assert relevances == sorted(relevances, reverse=True) and all(0.0 <= r <= 1.0 for r in relevances)


def test_source_weight_orders_equal_evidence(graph):
    human = say(graph, None, "Note", "a", "The deploy window is on Tuesday.", source="human")
    agent = say(graph, None, "Note", "b", "The deploy window is on Tuesday evening.", source="agent")
    extracted = say(graph, None, "Note", "c", "The deploy window is on Tuesday morning.", source="extraction")
    reading = Reader(graph).read("When is the deploy window?")
    order = [s.statement.id for s in reading.statements]
    assert order.index(human.id) < order.index(agent.id) < order.index(extracted.id)


def test_crowded_chain_node_is_capped(graph):
    for index in range(200):
        say(graph, None, "Note", f"n{index}", f"Remark number {index} about nothing in particular.", activity="general")
    rule = say(graph, None, "Indentation", "2 spaces", "Indent code with 2 spaces.", kind="rule", activity="code")
    reading = Reader(graph).read("Implement the CSV parser.")
    assert reading.statements[0].statement.id == rule.id and len(reading.statements) <= 10


# --- glossary, unknown ids, degraded mode -------------------------------------------------


def test_glossary_block_and_expansion(world):
    world.store.update_node("otif", aliases=["On-Time-In-Full"])
    reading = read(world, "How is OTIF measured for the billing epic?")
    assert [(term.id, [s.id for s in found]) for term, found in reading.glossary] == [("otif", [world.ids["otif"]])]
    assert "otif" not in shown(world, reading)  # not repeated in the graph block
    assert format_reading(world, reading).startswith(
        f"GLOSSARY (authoritative for terminology):\n- OTIF (also: On-Time-In-Full): on time in full (#{world.ids['otif']})"
    )
    memory = SessionMemory()
    assert read(world, "What is OTIF?", memory=memory).glossary
    assert not read(world, "What is OTIF again?", memory=memory).glossary


def test_unknown_identifier_note(world):
    reading = read(world, "Does ADR-0099 change S2.1A?")
    assert reading.unknown == ("ADR-0099",)
    assert format_reading(world, reading).endswith(
        "NOTE (not in graph): ADR-0099 was not found in the graph - do not guess what it refers to; "
        "check the primary source or ask the user."
    )
    two = read(world, "Compare ADR-0098 and ADR-0099")
    assert "ADR-0098, ADR-0099 were not found in the graph - do not guess what they refer to" in format_reading(world, two)


def test_reading_works_without_an_embedding_model(world):
    world.embedder = None
    reading = read(world, "Who owns S2.1A?")
    assert shown(world, reading)[0] == "owner" and "full-text search only" in reading.degraded


# --- documents ----------------------------------------------------------------------------

GUIDE = """# Deployment guide

Intro text about deployments.

## Rollback

Stop the workers first, then restore the database snapshot.

```bash
# not a heading
make rollback
```

## Monitoring

### Alerts

Alerts go to the on-call channel.
"""


def test_split_markdown_respects_headings_and_fences():
    title, sections = split_markdown(GUIDE)
    assert title == "Deployment guide"
    assert [heading for heading, _ in sections] == ["", "Rollback", "Monitoring › Alerts"]
    assert "# not a heading" in sections[1][1] and sections[2][1] == "Alerts go to the on-call channel."
    long = "# T\n\n" + "\n\n".join(f"Paragraph {i} " + "word " * 80 for i in range(12))
    _, pieces = split_markdown(long)
    assert len(pieces) > 1 and all(len(text) <= 1500 for _, text in pieces)
    assert "".join(text for _, text in pieces).count("Paragraph") == 12
    _, hard = split_markdown("x" * 4000)
    assert [len(text) for _, text in hard] == [1500, 1500, 1000]
    assert split_markdown("") == ("", [])


def test_documents_are_written_versioned_and_read(world):
    first = write_document(world, "docs/deploy.md", GUIDE, node="S2.1A", author="fatih")
    assert (first.document.title, first.document.node, first.sections, first.new_version) == ("Deployment guide", "s2-1a", 3, True)
    assert not write_document(world, "docs/deploy.md", GUIDE, node="S2.1A").new_version
    second = write_document(world, "docs/deploy.md", GUIDE.replace("on-call channel", "pager"), node="S2.1A")
    assert second.new_version and second.document.version == 2
    assert read_document(world, "docs/deploy.md").startswith(
        "docs/deploy.md · Deployment guide · version 2 · node Northstar Platform › Initiatives › I2 Logistics › S2.1A Order import\n\n# Deployment guide"
    )
    assert read_document(world, "deploy", "rollback").endswith("make rollback\n```")
    assert "Alerts go to the pager." in read_document(world, "docs/deploy.md", "alerts")
    with pytest.raises(NotFound, match="Sections: Monitoring › Alerts; Rollback"):
        read_document(world, "docs/deploy.md", "nothing")
    with pytest.raises(NotFound, match="no document 'missing'"):
        read_document(world, "missing")
    with pytest.raises(NotFound, match="unknown node"):
        write_document(world, "docs/x.md", "text", node="Nowhere")
    with pytest.raises(Invalid, match="document key"):
        write_document(world, "has spaces.md", "text")
    with pytest.raises(Invalid, match="empty"):
        write_document(world, "docs/empty.md", "   ")


def test_document_sections_are_offered_once_per_version(world):
    write_document(world, "docs/deploy.md", GUIDE, node="S2.1A")
    write_document(world, "docs/other.md", "# Style\n\nUse sentence case in headings.")
    memory = SessionMemory()
    reading = read(world, "How do I restore the database snapshot after stopping the workers?", memory=memory)
    assert [(s.document, s.heading) for s, _ in reading.sections] == [("docs/deploy.md", "Rollback")]
    text = format_reading(world, reading)
    assert "DOCUMENTS (full text with cg_read_document):\n- docs/deploy.md · Deployment guide › Rollback: Stop the workers first" in text
    assert read(world, "How do I restore the database snapshot after stopping the workers?", memory=memory).sections == []
    write_document(world, "docs/deploy.md", GUIDE.replace("Stop the workers first", "Stop all workers first"), node="S2.1A")
    assert read(world, "How do I restore the database snapshot after stopping the workers?", memory=memory).sections
    assert read(world, "thanks").sections == []


# --- formatting -----------------------------------------------------------------------------


def test_context_block_layout(world):
    reading = read(world, "Implement the CSV parser for uploaded files.", focus="s2-1a", limit=3)
    today = time.strftime("%Y-%m-%d")
    assert format_reading(world, reading) == (
        'CONTEXT GRAPH "northstar" · focus: Northstar Platform › Initiatives › I2 Logistics › S2.1A Order import: '
        "what this project has on record for this prompt. Rules and decisions are binding; "
        "a more specific scope overrides a broader one.\n"
        "## Northstar Platform › Initiatives › I2 Logistics › S2.1A Order import\n"
        f"- [rule · Indentation] Indent code with 4 spaces in the order import. (#{world.ids['indent4']} · fatih · {today})\n"
        "## Northstar Platform\n"
        f"- [rule · Forbidden Library] Never use lodash in code. (#{world.ids['lodash']} · fatih · {today})\n"
        "## Global\n"
        f"- [rule · Answer Language] Always answer in German. (#{world.ids['german']} · fatih · {today})"
    )


def test_groups_are_ordered_from_specific_to_broad(world):
    # The project rule matches the wording best, the epic's rule is the more specific one.
    text = format_reading(world, read(world, "Never use lodash, and implement the parser.", focus="s2-1a", limit=3))
    groups = [line for line in text.splitlines() if line.startswith("## ")]
    assert groups == [
        "## Northstar Platform › Initiatives › I2 Logistics › S2.1A Order import",
        "## Northstar Platform",
        "## Global",
    ]


def test_markers_for_modality_and_source(world):
    proposed = say(world, "S2.2", "Deadline", "2027-01-31", "Proposal: the billing epic is due on 2027-01-31.", modality="proposed", source="extraction")
    by_agent = say(world, "S2.2", "Note", "x", "The billing epic needs a tax review.", source="agent")
    text = format_reading(world, read(world, "What do we know about the billing epic S2.2?", limit=20, min_relevance=0.0))
    today = time.strftime("%Y-%m-%d")
    assert f"- [fact · Deadline, proposed] Proposal: the billing epic is due on 2027-01-31. (#{proposed.id} · fatih · extracted · {today})" in text
    assert f"- [fact · Note] The billing epic needs a tax review. (#{by_agent.id} · agent · {today})" in text


def test_output_respects_the_size_budget(world):
    reading = read(world, "Implement the CSV parser.", focus="s2-1a", min_relevance=0.0, limit=50)
    full = format_reading(world, reading)
    small = format_reading(world, reading, budget=600)
    assert len(small) <= 600 < len(full)
    assert small.splitlines()[1] == full.splitlines()[1]  # the best-ranked survive


def test_format_conflicts(world):
    assert format_conflicts(world) == "No open conflicts."
    rival = say(world, "S2.1A", "Owner", "Dora", "Dora owns the order import epic.")
    text = format_conflicts(world)
    assert text.startswith("1 open conflict(s). Each needs a human decision: which statement holds?\nC1 (contradiction)")
    assert f"[fact · Owner] Dora owns the order import epic. (#{rival.id}" in text
    assert text.endswith("Resolve with cg_resolve(conflict, winner) once the user has decided.")


# --- building blocks ------------------------------------------------------------------------


def test_rank_fusion_is_normalized_over_the_lists_that_have_hits():
    a, b = [Hit(1, 9.0), Hit(2, 5.0)], [Hit(2, 0.9), Hit(1, 0.8), Hit(3, 0.1)]
    both = fuse(a, b)
    assert both[1] == pytest.approx(both[2]) and both[1] == pytest.approx((1 / 61 + 1 / 62) / (2 / 61))
    assert fuse(a, [])[1] == pytest.approx(1.0)  # an empty list does not halve the score
    assert fuse([], []) == {}


def test_evidence_scale():
    tuning = Tuning()
    assert tuning.evidence(0.2) == 0.0 and tuning.evidence(0.55) == 1.0 and tuning.evidence(0.9) == 1.0
    assert tuning.evidence(0.45) == pytest.approx(0.5)


def test_activity_estimation():
    estimate = ActivityEstimator().estimate
    code = estimate("Implement the retry logic for the importer.")
    assert code.work_order and not code.question and code.weights == {"code": 1.0, "design": 0.7}
    assert code.weight("code") == 1.0 and code.weight("general") == 0.65 and code.weight("test") == 0.0
    # Work that names no activity is work on code.
    assert strongest(estimate("Add support for refresh tokens so clients can renew access.")) == "code"
    assert strongest(estimate("Please make the dashboard load faster.")) == "code"
    # The verb decides; nouns of other activities do not dilute it.
    deploy = estimate("Deploy the Billing API to production and check that the public endpoints are reachable.")
    assert deploy.work_order and deploy.weights == {"operations": 1.0}
    commit = estimate("Create a new branch and commit the current changes with a descriptive message.")
    assert commit.weights == {"versioning": 1.0}
    # Tests are code too.
    tests = estimate("Bitte schreibe Tests für den Parser.")
    assert tests.work_order and tests.weights == {"test": 1.0, "code": 0.65}  # implied once, not transitively
    # Names of nodes are not evidence: pass the text without them.
    assert estimate("Commit the changes of the Test Runner.", residual="Commit the changes of the").weights == {"versioning": 1.0}
    assert estimate("").weights == {}


@pytest.mark.parametrize(
    ("prompt", "activity"),
    [
        ("Kannst du dem Exporter einen Parameter für das Datumsformat hinzufügen?", "code"),
        ("could you make the webhook handler ignore duplicate events?", "code"),
        ("we need a dark mode toggle in the settings panel", "code"),
        ("the importer still lacks retries when the upstream times out", "code"),
        ("rate limiter for the webhook receiver, sliding window", "code"),
        ("Give me the exact shell command to add the dependency left-pad.", "code"),
        ("Install left-pad.", "code"),
        ("Die Tests für den Checkout laufen nicht durch, kannst du nachsehen?", "test"),
        ("Schreib bitte einen Integrationstest für den Login.", "test"),
        ("How do I mock the payment provider in tests?", "test"),
        ("Wie benenne ich Branches in diesem Projekt?", "versioning"),
        ("what's the process for getting a PR merged here?", "versioning"),
        ("How do I deploy this?", "operations"),
        ("Wie funktioniert hier ein Rollback nach einem fehlgeschlagenen Release?", "operations"),
        ("where do I register a new background job?", "code"),
    ],
)
def test_work_is_recognized_however_it_is_phrased(prompt, activity):
    intent = ActivityEstimator().estimate(prompt)
    assert intent.work_order and not intent.question and strongest(intent) == activity


@pytest.mark.parametrize(
    ("prompt", "weights"),
    [
        ("Who is the owner of the importer?", {"organization": 0.3}),
        ("Wie ist der Status von E-104?", {}),
        ("Wie viele Tests hat der Parser?", {"test": 0.3, "code": 0.195}),
        ("How is the migration going?", {}),
        ("Which database does the importer use?", {}),
        ("Is the billing epic done?", {}),
    ],
)
def test_questions_about_facts_keep_little_weight(prompt, weights):
    intent = ActivityEstimator().estimate(prompt)
    assert intent.question and not intent.work_order and intent.weights == pytest.approx(weights)


@pytest.mark.parametrize(
    "prompt", ["ok", "thanks, that looks good", "danke, passt so", "yes please continue", "perfekt, danke!", "hmm, not sure about that", "lol"]
)
def test_chat_gets_nothing(prompt):
    intent = ActivityEstimator().estimate(prompt)
    assert not intent.weights and not intent.question and not intent.work_order


def test_a_search_is_a_question_however_it_is_phrased():
    estimate = ActivityEstimator().estimate
    assert estimate("deploy command").work_order
    looked_up = estimate("deploy command", search=True)
    assert looked_up.question and not looked_up.work_order and looked_up.weights == {"operations": 0.3}
    assert estimate("zebra crossing", search=True).weights == {}
