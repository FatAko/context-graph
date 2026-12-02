"""Placement, aspect validation, the slot check and human-beats-agent - all deterministic."""

from __future__ import annotations

import time

import pytest

from contextgraph import paths
from contextgraph.constants import ROOT_ID
from contextgraph.embedding import HashEmbedder
from contextgraph.errors import Invalid, NotFound
from contextgraph.graph import Graph
from contextgraph.model import Node
from contextgraph.placement import NodeRef
from contextgraph.slots import relate
from contextgraph.store import SQLiteStore
from contextgraph.writer import Proposal, ProposalError, modality_from_text
from helpers import SETTINGS, edit, write_graph


def say(graph, node, aspect, value, text=None, *, source="extraction", focus=None, **more):
    """Write one statement through the real write path."""
    path = tuple(node) if isinstance(node, (list, tuple)) else ((node,) if node else ())
    proposal = Proposal(aspect=aspect, value=value, text=text or f"{aspect} is {value}.", node=path, **more)
    return graph.writer.write(proposal, source=source, focus=focus or graph.default_focus(), author="tester")


@pytest.fixture
def epic(graph):
    """I2 > S2.1A Order import, both created through statements."""
    say(graph, "I2 Logistics", "Status", "open", type="initiative")
    say(graph, ["I2", "S2.1A Order import"], "Status", "planned", type="epic")
    return graph.store.get_node("s2-1a")


# --- recognition -------------------------------------------------------------------


def test_recognition_order_id_pattern_name_alias(graph, epic):
    placer = graph.placer
    assert placer.recognize("s2-1a").id == "s2-1a"  # node id
    assert placer.recognize("northstar").id == "northstar"  # scaffold id
    assert placer.recognize("the epic S2.1A, as discussed").id == "s2-1a"  # id_pattern hit inside text
    assert placer.recognize("S2.1A Order import").id == "s2-1a"  # exact name
    assert placer.recognize("NSP").id == "northstar"  # alias
    assert placer.recognize("order import") is None  # neither id, pattern, name nor alias
    assert placer.recognize("") is None


def test_identifier_becomes_id_alias_and_type(graph, epic):
    assert (epic.id, epic.name, epic.type, epic.aliases) == ("s2-1a", "S2.1A Order import", "epic", ("S2.1A",))
    assert graph.store.get_node("i2").aliases == ("I2",)
    # The pattern decides the type, whatever the model proposed.
    result = say(graph, "ADR-0040 Use gRPC", "Affects", "S2.1A", type="story")
    assert result.node.type == "adr" and result.node.id == "adr-0040"


def test_bare_identifier_gets_its_full_name_later(graph):
    first = say(graph, "S3.2", "Status", "open", type="epic")
    assert first.node.name == "S3.2"
    second = say(graph, "S3.2 Returns portal", "Status", "open")
    assert second.node.id == first.node.id == "s3-2"
    assert second.node.name == "S3.2 Returns portal" and second.node.aliases == ("S3.2",)
    assert say(graph, "S3.2", "Indentation", "2 spaces").node.name == "S3.2 Returns portal"


def test_the_kind_of_thing_is_not_part_of_its_name(graph, epic):
    created = say(graph, ["S2.1A", "Portal login page story"], "Status", "open", type="story").node
    assert (created.name, created.id) == ("Portal login page", "portal-login-page")
    assert say(graph, "Portal login page story", "Status", "done", revision=True).node.id == "portal-login-page"
    assert say(graph, "Portal login page", "Deadline", "2027-01-31").node.id == "portal-login-page"
    assert say(graph, "User Story Mapping", "Status", "open", type="story").node.name == "User Story Mapping"
    assert graph.placer.recognize("the epic") is None


def test_a_capitalized_type_word_belongs_to_the_name_of_a_new_node(graph, epic):
    named = say(graph, ["S2.1A", "Returns Story"], "Status", "open", type="story").node
    assert (named.name, named.id) == ("Returns Story", "returns-story")
    assert say(graph, "Returns Story", "Deadline", "2027-02-28").node.id == "returns-story"


def test_the_type_word_is_optional_when_referring_to_a_node(graph, epic):
    plain = say(graph, ["S2.1A", "Upload progress bar"], "Status", "open", type="story").node
    named = say(graph, ["S2.1A", "Returns Story"], "Status", "open", type="story").node
    nodes_before = len(graph.store.nodes(scaffold=False))
    # Added by the speaker, in any spelling: still the story that exists.
    assert say(graph, "Upload progress bar Story", "Deadline", "2027-03-31").node.id == plain.id
    assert say(graph, "upload progress bar story", "Status", "done", revision=True).node.id == plain.id
    # Left out by the speaker: still the story whose name carries the word.
    assert say(graph, "Returns", "Status", "done", revision=True).node.id == named.id
    assert len(graph.store.nodes(scaffold=False)) == nodes_before
    # Only for a node of that type: "the Upload progress bar epic" is something else.
    other = say(graph, ["I2", "Upload progress bar epic"], "Status", "planned", type="epic").node
    assert other.id != plain.id and other.type == "epic"


def test_statement_without_node_lands_on_the_focus(graph, epic):
    assert say(graph, None, "Indentation", "4 spaces", focus="s2-1a").node.id == "s2-1a"
    assert say(graph, None, "Indentation", "2 spaces").node.id == "northstar"  # default focus: the single top node
    assert say(graph, "global", "Indentation", "tabs").node.id == ROOT_ID


def test_ambiguous_names_are_settled_by_the_focus(graph, epic):
    say(graph, ["I2", "S2.2 Billing"], "Status", "open", type="epic")
    say(graph, ["S2.1A", "CSV upload"], "Status", "open", type="story")
    say(graph, ["S2.2", "CSV upload"], "Status", "open", type="story")
    stories = graph.store.find_nodes(name="CSV upload")
    assert [s.parent for s in stories] == ["s2-1a", "s2-2"] and stories[1].id == "s2-2-csv-upload"
    assert say(graph, "CSV upload", "Status", "done", focus="s2-2", revision=True).node.parent == "s2-2"
    assert say(graph, "CSV upload", "Status", "done", focus="s2-1a", revision=True).node.parent == "s2-1a"
    assert say(graph, ["S2.2", "CSV upload"], "Deadline", "2026-12-24", focus="s2-1a").node.parent == "s2-2"


# --- placement ---------------------------------------------------------------------


def test_scaffold_only_type_is_refused_and_nothing_is_written(graph):
    before = graph.store.counts()
    result = say(graph, "Southstar", "Indentation", "2 spaces", type="project")
    assert result.outcome == "refused" and not result.written
    assert "type 'project' is scaffold-only" in result.reason
    assert graph.store.counts() == before and graph.store.find_nodes(name="Southstar") == []
    assert graph.store.journal(kind="refused")[0]["reason"] == result.reason


def test_new_node_needs_a_known_type(graph):
    assert "a new node needs a type" in say(graph, "Mystery", "Indentation", "2").reason
    assert "unknown type 'gadget'" in say(graph, "Mystery", "Indentation", "2", type="gadget").reason
    assert "a node name is a name, not a sentence" in say(graph, "x" * 90, "Indentation", "2", type="person").reason


def test_named_parent_of_a_fitting_type_wins(graph, epic):
    assert epic.parent == "i2" and not epic.unassigned
    story = say(graph, "Retry logic", "Status", "open", type="story", parent="S2.1A").node
    assert story.parent == "s2-1a" and not story.unassigned


def test_without_parent_the_anchor_is_used(graph):
    person = say(graph, "Anna", "Indentation", "2 spaces", type="person").node
    assert (person.parent, person.unassigned) == ("team", False)
    initiative = say(graph, "I7 Growth", "Status", "open", type="initiative").node
    assert (initiative.parent, initiative.unassigned) == ("initiatives", False)


def test_unknown_parent_marks_the_node_unassigned(graph):
    result = say(graph, ["I9", "S9.1 Loyalty"], "Status", "open", type="epic")
    assert result.outcome == "stored"
    assert (result.node.parent, result.node.unassigned) == ("initiatives", True)
    assert "parked below 'Initiatives' as unassigned" in result.summary()
    assert [n.id for n in graph.store.nodes(unassigned=True)] == ["s9-1"]
    # A parent of the wrong type does not count either.
    story = say(graph, ["Team", "Fix typo"], "Status", "open", type="story").node
    assert (story.parent, story.unassigned) == ("initiatives", True)


def test_several_anchors_the_one_nearest_to_the_focus_wins(cg_home):
    scaffold = """
    version: 1
    nodes:
      - id: north
        name: North
        type: project
        children: [{id: north-team, name: North Team, type: area}]
      - id: south
        name: South
        type: project
        children: [{id: south-team, name: South Team, type: area}]
    """
    ontology = """
    version: 1
    types:
      project: {description: A project., scaffold_only: true}
      area: {description: An area., scaffold_only: true}
      person: {description: A human., anchor: [north-team, south-team]}
    aspects:
      Role: {description: Role of a person., cardinality: multi}
    """
    write_graph("two", scaffold=scaffold, ontology=ontology)
    graph = Graph.open("two", embedder=HashEmbedder(), store=SQLiteStore(":memory:"))
    assert graph.default_focus() == ROOT_ID  # two top nodes: no implicit project
    assert say(graph, "Ada", "Role", "lead", type="person", focus="south").node.parent == "south-team"
    assert say(graph, "Bob", "Role", "dev", type="person", focus="north-team").node.parent == "north-team"
    assert say(graph, "Cy", "Role", "ops", type="person", focus=ROOT_ID).node.parent == "north-team"  # first in list
    graph.close()


def test_resolve_plans_without_writing(graph):
    revision = graph.store.revision()
    resolution = graph.placer.resolve(NodeRef(("Ben",), "person"))
    assert resolution.created and resolution.node is None and resolution.new.id == "ben"
    assert graph.store.get_node("ben") is None and graph.store.revision() == revision
    assert graph.placer.commit(resolution).parent == "team"


def test_drift_lists_nodes_that_would_now_be_placed_elsewhere(graph, epic):
    say(graph, "Anna", "Indentation", "2 spaces", type="person")
    assert graph.placer.drift() == []
    graph.store.move_node("anna", "decisions")
    graph.store.move_node("s2-1a", "initiatives")
    report = {node.id: reason for node, reason in graph.placer.drift()}
    assert report == {
        "anna": "is anchored at team, but sits below 'Decisions'",
        "s2-1a": "belongs below a node of type initiative, but sits below 'Initiatives' (area)",
    }
    graph.store.mark_unassigned("s2-1a")
    graph.store.mark_unassigned("i2")
    assert {n.id: r for n, r in graph.placer.drift()} == {"anna": "is anchored at team, but sits below 'Decisions'"}


# --- aspects -----------------------------------------------------------------------


def test_aspect_names_are_canonicalized(graph, epic):
    statement = say(graph, "S2.1A", "status (jira)", "In Progress").statement
    assert (statement.aspect, statement.view, statement.label) == ("Status", "Jira", "Status (Jira)")
    assert statement.cardinality == "single" and not statement.free_aspect


def test_other_view_notations_are_understood_when_aspect_and_view_are_declared(graph, epic):
    for label in ("Status [Jira]", "Status: Jira", "status - jira", "Status/Jira", "Status {Jira}", "Status [views: Jira]"):
        statement = say(graph, "S2.1A", label, "In Progress").statement
        assert statement is not None and (statement.aspect, statement.view, statement.free_aspect) == ("Status", "Jira", False), label
    # Nothing is guessed: an undeclared view in another notation stays a free aspect.
    odd = say(graph, "S2.1A", "Status [Confluence]", "open").statement
    assert odd.free_aspect and odd.aspect == "Status [Confluence]"
    assert say(graph, None, "Deploy: Window", "Tuesday").statement.free_aspect


def test_view_must_be_declared(graph, epic):
    result = say(graph, "S2.1A", "Status (Confluence)", "open")
    assert result.outcome == "refused"
    assert result.reason == "view 'Confluence' is not allowed for aspect 'Status' (allowed: Jira, Plan)"
    assert "view 'Fast' is not allowed for aspect 'Indentation' (allowed: none)" in say(graph, None, "Indentation (Fast)", "2").reason


def test_aspect_must_apply_to_the_node_type(graph):
    result = say(graph, "Anna", "Status", "open", type="person")
    assert result.outcome == "refused"
    assert result.reason == "aspect 'Status' does not apply to type 'person' (applies to: initiative, epic, story)"
    assert graph.store.get_node("anna") is None  # refused before the node was created


def test_unknown_aspect_is_stored_and_marked(graph):
    result = say(graph, None, "Cache Layer", "Redis")
    assert result.outcome == "stored" and result.statement.free_aspect
    assert (result.statement.aspect, result.statement.cardinality) == ("Cache Layer", "multi")
    assert graph.ontology.is_free(result.statement) and not graph.ontology.is_free(say(graph, None, "Indentation", "tabs").statement)
    assert [(use.label, use.free) for use in graph.store.aspect_usage(except_aspects=graph.ontology.aspects)] == [("Cache Layer", 1)]


def test_unknown_aspect_is_refused_when_free_aspects_are_rejected(cg_home):
    write_graph(settings=SETTINGS.replace("allow_marked", "reject"))
    graph = Graph.open("northstar", embedder=HashEmbedder(), store=SQLiteStore(":memory:"))
    result = say(graph, None, "Cache Layer", "Redis")
    assert result.outcome == "refused" and result.reason == "unknown aspect 'Cache Layer' (free_aspects: reject)"
    graph.close()


def test_protected_aspect_only_humans_write(graph):
    for source in ("agent", "extraction"):
        result = say(graph, None, "Budget", "50000", source=source)
        assert result.outcome == "refused" and result.reason == "aspect 'Budget' is protected: only humans may write it"
    assert say(graph, None, "Budget", "50000", source="human").outcome == "stored"


# --- slot check: one test per row of the table -------------------------------------


def test_row_same_value_is_a_duplicate(graph):
    first = say(graph, None, "Indentation", "4 spaces")
    second = say(graph, None, "Indentation", "Four  SPACES", "We indent with four spaces.")
    assert second.outcome == "merged" and second.merged_into == first.statement.id
    assert second.statement.status == "merged" and second.statement.replaced_by == first.statement.id
    assert [s.id for s in graph.store.statements_for(["northstar"])] == [first.statement.id]


def test_row_same_lifecycle_state_is_a_duplicate(graph, epic):
    first = say(graph, "S2.1A", "Status (Jira)", "Resolved")
    second = say(graph, "S2.1A", "Status (Jira)", "Closed", revision=True)
    assert second.outcome == "merged" and second.merged_into == first.statement.id
    assert graph.store.get_statement(second.statement.id).value == "Closed"  # the raw value is kept
    assert say(graph, "S2.1A", "Status (Plan)", "Closed").outcome == "stored"  # another view, another slot


def test_row_subset_is_unclear_and_goes_to_the_checker(graph):
    first = say(graph, None, "Indentation", "4 spaces")
    second = say(graph, None, "Indentation", "4 spaces in Python files", revision=True)
    assert second.outcome == "stored" and not second.superseded and not second.conflicts
    assert graph.store.get_statement(first.statement.id).active
    assert second.statement.id in graph.store.pending_checks()


def test_row_other_value_single_with_revision_supersedes(graph):
    first = say(graph, None, "Indentation", "2 spaces")
    second = say(graph, None, "Indentation", "tabs", "From now on we use tabs.", revision=True)
    assert second.outcome == "superseded" and second.superseded == [first.statement.id]
    old = graph.store.get_statement(first.statement.id)
    assert (old.status, old.replaced_by) == ("superseded", second.statement.id)
    assert graph.store.list_conflicts() == []


def test_row_other_value_single_without_revision_is_a_conflict(graph):
    first = say(graph, None, "Indentation", "2 spaces")
    second = say(graph, None, "Indentation", "tabs")
    assert second.outcome == "conflict"
    conflict = second.conflicts[0]
    assert conflict.kind == "contradiction" and conflict.statements == (first.statement.id, second.statement.id)
    assert graph.store.get_statement(first.statement.id).active and second.statement.active
    assert "a human has to decide" in second.summary()


def test_row_other_value_multi_both_stay(graph):
    first = say(graph, None, "Forbidden Library", "lodash")
    second = say(graph, None, "Forbidden Library", "moment", revision=True)
    assert second.outcome == "stored"
    assert graph.store.get_statement(first.statement.id).active and graph.store.list_conflicts() == []


def test_row_same_value_opposite_polarity(graph):
    banned = say(graph, None, "Forbidden Library", "lodash")
    lifted = say(graph, None, "Forbidden Library", "lodash", "lodash is allowed again.", polarity="-", revision=True)
    assert lifted.outcome == "superseded" and lifted.superseded == [banned.statement.id]
    again = say(graph, None, "Forbidden Library", "lodash", "lodash is forbidden.")
    assert again.outcome == "conflict" and again.conflicts[0].kind == "contradiction"


def test_typed_values_compare_by_meaning(graph):
    say(graph, None, "Deadline", "2026-12-24", source="human")
    assert say(graph, None, "Deadline", "24.12.2026").outcome == "merged"
    say(graph, None, "Budget", "50.000", source="human")
    assert say(graph, None, "Budget", "50,000", source="human").outcome == "merged"


def test_the_slot_check_takes_the_cardinality_from_the_ontology_of_today(graph):
    """What an aspect is, the current ontology says - not the copy a statement got when it was written."""
    files = paths.graph_dir("northstar") / "ontology.yaml"
    redis = say(graph, None, "Cache Layer", "Redis").statement
    varnish = say(graph, None, "Cache Layer", "Varnish").statement
    assert relate(varnish, redis, graph.ontology) == "none" and graph.ontology.cardinality_of(redis) == "multi"
    edit(files, "  Forbidden Library:", "  Cache Layer:\n    description: Cache technology.\n    cardinality: single\n  Forbidden Library:")
    graph.reload()
    assert (graph.store.get_statement(redis.id).cardinality, graph.ontology.cardinality_of(redis)) == ("multi", "single")
    assert relate(varnish, redis, graph.ontology) == "contradicts"
    replaced = say(graph, None, "Cache Layer", "Memcached", revision=True, source="human")
    assert replaced.outcome == "superseded" and replaced.superseded == [redis.id, varnish.id]
    # The other way round: an aspect that becomes multi-valued no longer sets its old statements against each other.
    two = say(graph, None, "Indentation", "2 spaces").statement
    edit(files, "    description: Indentation style and width.\n    cardinality: single", "    description: Indentation style and width.\n    cardinality: multi")
    graph.reload()
    four = say(graph, None, "Indentation", "4 spaces")
    assert four.outcome == "stored" and relate(four.statement, two, graph.ontology) == "none"
    assert (two.cardinality, graph.ontology.cardinality_of(two)) == ("single", "multi")
    # An aspect the ontology does not declare any more keeps what its statements were written with.
    edit(files, "  Indentation:\n    description: Indentation style and width.\n    cardinality: multi\n", "")
    graph.reload()
    assert graph.ontology.is_free(two) and graph.ontology.cardinality_of(two) == "single"


# --- human beats agent -------------------------------------------------------------


@pytest.mark.parametrize("source", ["agent", "extraction"])
def test_non_human_never_supersedes_a_human_statement(graph, source):
    human = say(graph, None, "Indentation", "2 spaces", source="human")
    other = say(graph, None, "Indentation", "tabs", "From now on tabs.", source=source, revision=True)
    assert other.outcome == "conflict" and other.conflicts[0].kind == "supersession"
    assert graph.store.get_statement(human.statement.id).active
    assert other.conflicts[0].note == "only a human may replace a human statement"


def test_agent_contradicting_a_human_is_rejected(graph):
    human = say(graph, None, "Indentation", "2 spaces", source="human")
    agent = say(graph, None, "Indentation", "tabs", source="agent")
    assert agent.outcome == "rejected" and agent.statement.status == "rejected"
    assert f"contradicts #{human.statement.id}" in agent.reason
    assert graph.store.get_statement(human.statement.id).active and graph.store.list_conflicts() == []


def test_human_contradicting_an_agent_rejects_the_agent_statement(graph):
    agent = say(graph, None, "Indentation", "tabs", source="agent")
    human = say(graph, None, "Indentation", "2 spaces", source="human")
    assert human.outcome == "stored" and human.statement.active
    assert graph.store.get_statement(agent.statement.id).status == "rejected"
    assert f"#{agent.statement.id} was rejected" in human.summary()


def test_human_supersedes_anyone_and_agents_supersede_each_other(graph):
    agent = say(graph, None, "Indentation", "tabs", source="agent")
    extraction = say(graph, None, "Indentation", "2 spaces", source="extraction", revision=True)
    assert extraction.superseded == [agent.statement.id]
    human = say(graph, None, "Indentation", "4 spaces", source="human", revision=True)
    assert human.superseded == [extraction.statement.id]


def test_duplicate_from_a_more_trusted_source_takes_over(graph):
    extraction = say(graph, None, "Indentation", "2 spaces", source="extraction")
    human = say(graph, None, "Indentation", "2 spaces", source="human")
    assert human.outcome == "stored" and human.statement.active
    old = graph.store.get_statement(extraction.statement.id)
    assert (old.status, old.replaced_by) == ("merged", human.statement.id)
    assert say(graph, None, "Indentation", "2 spaces", source="agent").outcome == "merged"


def test_supersession_needs_a_younger_statement(graph):
    current = say(graph, None, "Indentation", "2 spaces")
    late = graph.writer.write(
        Proposal(aspect="Indentation", value="tabs", text="Tabs from now on.", revision=True),
        source="extraction",
        focus="northstar",
        created_at=time.time() - 3600,
    )
    assert late.outcome == "conflict" and late.conflicts[0].note == "the new statement is not younger"
    assert graph.store.get_statement(current.statement.id).active


# --- modality ----------------------------------------------------------------------


def test_a_proposal_stands_beside_a_valid_statement(graph):
    valid = say(graph, None, "Indentation", "2 spaces")
    proposal = say(graph, None, "Indentation", "tabs", "Proposal: switch to tabs.", modality="proposed", revision=True)
    assert proposal.outcome == "stored" and proposal.statement.modality == "proposed"
    assert graph.store.get_statement(valid.statement.id).active and graph.store.list_conflicts() == []
    assert say(graph, None, "Indentation", "tabs", modality="proposed").outcome == "merged"
    assert say(graph, None, "Indentation", "2 spaces", modality="proposed").outcome == "merged"


def test_a_decision_settles_the_matching_proposal(graph):
    proposal = say(graph, None, "Indentation", "tabs", modality="proposed")
    decision = say(graph, None, "Indentation", "tabs", "We decided on tabs.")
    assert decision.outcome == "superseded" and decision.superseded == [proposal.statement.id]
    assert graph.store.get_statement(proposal.statement.id).status == "superseded"


def test_modality_fallback_from_wording():
    assert modality_from_text("tabs", "Proposal: use tabs") == "proposed"
    assert modality_from_text("Vorschlag: Tabs", "x") == "proposed"
    assert modality_from_text("tbd", "The database is not yet decided") == "open"
    assert modality_from_text("tabs", "We use tabs") == "valid"


# --- references and edges ----------------------------------------------------------


def test_reference_creates_target_and_edge(graph, epic):
    result = say(graph, "S2.1A", "Owner", "Anna Müller", "Anna Müller owns the order import.")
    assert [n.id for n in result.created_nodes] == ["anna-muller"]
    assert graph.store.get_node("anna-muller").parent == "team"
    assert [(e.source, e.type, e.target) for e in graph.store.edges_of(["s2-1a"])] == [("s2-1a", "OWNED_BY", "anna-muller")]
    assert result.statement.value == "Anna Müller" and result.statement.value_key == "anna-muller"
    # Another spelling of the same person is the same value.
    assert say(graph, "S2.1A", "Owner", "anna mueller").outcome == "merged"


def test_superseding_a_reference_moves_the_edge(graph, epic):
    say(graph, "S2.1A", "Owner", "Anna")
    result = say(graph, "S2.1A", "Owner", "Ben", "Ben takes over the order import.", revision=True)
    assert result.outcome == "superseded"
    assert [e.target for e in graph.store.edges_of(["s2-1a"])] == ["ben"]


def test_proposals_create_no_edges(graph, epic):
    result = say(graph, "S2.1A", "Owner", "Cleo", "Cleo could take over.", modality="proposed")
    assert result.outcome == "stored" and graph.store.edges_of(["s2-1a"]) == []
    assert graph.store.get_node("cleo") is not None


def test_reference_targets_respect_type_and_lists(graph, epic):
    say(graph, ["I2", "S2.2 Billing"], "Status", "open", type="epic")
    result = say(graph, "ADR-0040", "Affects", "S2.1A and S2.2", type="adr")
    assert sorted(e.target for e in graph.store.edges_of(["adr-0040"])) == ["s2-1a", "s2-2"]
    assert result.statement.value_key == "s2-1a|s2-2"
    # "Anna" exists only as a person: an epic or story of that name cannot be created without a type.
    say(graph, "Anna", "Indentation", "2", type="person")
    unresolved = say(graph, "ADR-0040", "Affects", "Anna")
    assert unresolved.outcome == "stored" and any("no edge for 'Anna'" in note for note in unresolved.notes)
    assert len(graph.store.edges_of(["adr-0040"])) == 2


# --- human decisions ---------------------------------------------------------------


def test_resolving_a_conflict_keeps_the_winner(graph):
    first = say(graph, None, "Indentation", "2 spaces")
    second = say(graph, None, "Indentation", "tabs")
    conflict = second.conflicts[0]
    with pytest.raises(Invalid, match="not part of conflict"):
        graph.writer.resolve_conflict(conflict.id, 999)
    resolved = graph.writer.resolve_conflict(conflict.id, second.statement.id, by="fatih")
    assert not resolved.open and resolved.winner == second.statement.id
    assert graph.store.get_statement(first.statement.id).status == "rejected"
    assert graph.store.get_statement(second.statement.id).active
    with pytest.raises(Invalid, match="already resolved"):
        graph.writer.resolve_conflict(conflict.id, first.statement.id)
    with pytest.raises(NotFound, match="unknown conflict C99"):
        graph.writer.resolve_conflict(99, 1)


def test_everything_that_competes_for_one_slot_is_one_conflict(graph, epic):
    first = say(graph, None, "Indentation", "2 spaces")
    second = say(graph, None, "Indentation", "tabs")
    third = say(graph, None, "Indentation", "8 spaces")
    ids = (first.statement.id, second.statement.id, third.statement.id)
    assert third.outcome == "conflict" and len(third.conflicts) == 1
    assert [c.statements for c in graph.store.list_conflicts()] == [ids]  # one conflict, not three pairs
    assert third.conflicts[0].id == second.conflicts[0].id
    # The same aspect on another node is another slot and another conflict.
    say(graph, "S2.1A", "Indentation", "2 spaces")
    elsewhere = say(graph, "S2.1A", "Indentation", "tabs")
    assert len(graph.store.list_conflicts()) == 2 and elsewhere.conflicts[0].id != third.conflicts[0].id
    # One decision settles the slot.
    graph.writer.resolve_conflict(third.conflicts[0].id, second.statement.id, by="fatih")
    assert [graph.store.get_statement(i).status for i in ids] == ["rejected", "active", "rejected"]
    assert [c.id for c in graph.store.list_conflicts()] == [elsewhere.conflicts[0].id]
    # A value that comes afterwards competes with the winner only.
    late = say(graph, None, "Indentation", "3 spaces")
    assert late.conflicts[0].statements == (second.statement.id, late.statement.id)


def test_a_slot_is_the_same_slot_however_its_aspect_is_spelled(graph):
    """Writer, checker and reader have to see the slot the store sees, or one slot gets two conflicts."""
    first = say(graph, None, "Cache Layer", "Redis")
    opposite = say(graph, None, "cache-layer", "Redis", polarity="-")
    beside = say(graph, None, "Cache Layer", "Memcached")  # multi-valued: stands beside the others
    assert (opposite.outcome, beside.outcome) == ("conflict", "stored")
    assert first.statement.slot == opposite.statement.slot == ("northstar", "cache layer", "")
    joined = graph.writer.contest("contradiction", [first.statement.id, beside.statement.id], "as the checker would")
    members = (first.statement.id, opposite.statement.id, beside.statement.id)
    assert [(c.id, c.statements) for c in graph.store.list_conflicts()] == [(joined.id, members)]


def test_conflicts_of_another_kind_on_the_slot_stay_apart(graph):
    human = say(graph, None, "Indentation", "2 spaces", source="human")
    contradiction = say(graph, None, "Indentation", "tabs", source="human")
    replacement = say(graph, None, "Indentation", "4 spaces", source="agent", revision=True)
    kinds = sorted(c.kind for c in graph.store.list_conflicts())
    assert kinds == ["contradiction", "supersession"]
    assert contradiction.conflicts[0].statements == (human.statement.id, contradiction.statement.id)
    assert replacement.conflicts[0].statements == (human.statement.id, contradiction.statement.id, replacement.statement.id)


def test_a_decision_also_closes_what_it_settles_elsewhere(graph, epic):
    first = say(graph, None, "Indentation", "2 spaces")
    second = say(graph, None, "Indentation", "tabs")
    other = say(graph, "S2.1A", "Indentation", "8 spaces")
    across = graph.store.open_conflict("contradiction", [first.statement.id, other.statement.id], "found by the checker across two nodes")
    graph.writer.resolve_conflict(second.conflicts[0].id, second.statement.id)
    assert graph.store.list_conflicts() == []  # the loser is gone, so nothing is left to decide across the nodes
    assert graph.store.get_conflict(across.id).note == f"settled by #{second.statement.id}"
    assert graph.store.get_statement(other.statement.id).active


def test_resolving_a_supersession_conflict_marks_the_old_one_superseded(graph):
    human = say(graph, None, "Indentation", "2 spaces", source="human")
    agent = say(graph, None, "Indentation", "tabs", source="agent", revision=True)
    graph.writer.resolve_conflict(agent.conflicts[0].id, agent.statement.id)
    old = graph.store.get_statement(human.statement.id)
    assert (old.status, old.replaced_by) == ("superseded", agent.statement.id)


def test_a_later_supersession_closes_the_open_conflict(graph):
    say(graph, None, "Indentation", "2 spaces")
    second = say(graph, None, "Indentation", "tabs")
    final = say(graph, None, "Indentation", "4 spaces", "From now on 4 spaces.", revision=True)
    assert sorted(final.superseded) == sorted(second.conflicts[0].statements)
    assert graph.store.list_conflicts() == []
    closed = graph.store.get_conflict(second.conflicts[0].id)
    assert closed.note == f"settled by #{final.statement.id}" and closed.winner is None


def test_forget_rejects_but_keeps_the_statement(graph):
    first = say(graph, None, "Indentation", "2 spaces")
    second = say(graph, None, "Indentation", "tabs")
    forgotten = graph.writer.forget(second.statement.id, by="fatih")
    assert forgotten.status == "rejected" and graph.store.get_statement(second.statement.id).text == "Indentation is tabs."
    assert graph.store.list_conflicts() == []  # nothing left to decide
    assert graph.store.get_statement(first.statement.id).active
    with pytest.raises(NotFound, match="unknown statement #999"):
        graph.writer.forget(999)


# --- proposals from loosely typed JSON ---------------------------------------------


def test_proposal_from_raw_coerces_whatever_a_model_returns():
    proposal = Proposal.from_raw(
        {
            "node": ["Northstar", None, " Importer "],
            "type": "Component",
            "aspect": ["Status", "(Jira)"],
            "value": 4,
            "kind": "RULE",
            "modality": None,
            "activity": "juggling",
            "revision": "yes",
            "polarity": "-",
            "text": {"en": "Four."},
        }
    )
    assert proposal.node == ("Northstar", "Importer") and proposal.type == "component"
    assert (proposal.aspect, proposal.value, proposal.text) == ("Status; (Jira)", "4", "en: Four.")
    assert (proposal.kind, proposal.modality, proposal.activity) == ("rule", "valid", "general")
    assert proposal.revision is True and proposal.polarity == "-"
    assert Proposal.from_raw({"node": "x", "aspect": "A", "value": "v"}).text == "A: v"
    assert Proposal.from_raw({"aspect": "A", "value": "Proposal: v"}).modality == "proposed"
    for broken in ("text", {"value": "v"}, {"aspect": "A", "value": None}, {"aspect": "", "value": "v"}):
        with pytest.raises(ProposalError):
            Proposal.from_raw(broken)


def test_statements_survive_without_an_embedder(cg_home):
    write_graph()
    graph = Graph.open("northstar", embedder=None, store=SQLiteStore(":memory:"))
    result = say(graph, None, "Indentation", "2 spaces", "Two spaces everywhere.")
    assert result.outcome == "stored"
    assert [h.id for h in graph.store.search_text("spaces")] == [result.statement.id]
    graph.close()


def test_node_ids_never_collide(graph):
    graph.store.create_node(Node("anna-m", "Someone Else", "person", "team"))
    first = say(graph, "Anna M.", "Indentation", "2", type="person")
    assert (first.node.id, first.node.name) == ("team-anna-m", "Anna M.")
    graph.store.update_node("team-anna-m", name="Renamed")
    second = say(graph, "Anna M.", "Indentation", "2", type="person")
    assert second.node.id == "anna-m-2"
    # A reference that *is* an existing id means that node.
    assert say(graph, "anna-m", "Indentation", "4").node.name == "Someone Else"
