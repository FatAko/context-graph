"""Scaffold sync, rules against existing data, last valid state, and the focus subgraph."""

from __future__ import annotations

import pytest

from contextgraph import paths
from contextgraph.config import ConfigError
from contextgraph.constants import ROOT_ID
from contextgraph.embedding import HashEmbedder
from contextgraph.focus import common_ancestor_depth, default_focus, focus_scope, tree_distance
from contextgraph.graph import Graph
from contextgraph.model import Document, Edge, Node
from contextgraph.store import SQLiteStore
from contextgraph.writer import Proposal
from helpers import ONTOLOGY, SETTINGS, edit, write_graph


def say(graph, node, aspect, value, **more):
    path = tuple(node) if isinstance(node, (list, tuple)) else ((node,) if node else ())
    proposal = Proposal(aspect=aspect, value=value, text=f"{aspect} is {value}.", node=path, **more)
    return graph.writer.write(proposal, source="extraction", focus=graph.default_focus())


def open_on_disk(name="northstar", **kwargs):
    return Graph.open(name, embedder=HashEmbedder(), **kwargs)


# --- scaffold sync -----------------------------------------------------------------


def test_scaffold_nodes_are_created_below_the_root(graph):
    top = graph.store.get_node("northstar")
    assert (top.parent, top.scaffold, top.type, top.aliases) == (ROOT_ID, True, "project", ("NSP", "Northstar"))
    assert top.description == "Build and operate the Northstar order platform."
    assert [n.id for n in graph.store.children("northstar")] == ["initiatives", "decisions", "team", "glossary"]
    assert all(n.scaffold for n in graph.store.children("northstar"))


def test_renaming_a_scaffold_node_keeps_everything_attached(cg_home):
    folder = write_graph()
    graph = open_on_disk()
    statement = say(graph, "team", "Indentation", "2 spaces").statement
    edit(folder / "scaffold.yaml", "name: Team,       ", "name: People,")
    report = graph.reload()
    assert report.updated == ["team"] and not report.created
    node = graph.store.get_node("team")
    assert node.name == "People" and graph.store.get_statement(statement.id).node == "team"
    assert graph.files.scaffold.nodes["team"].name == "People"
    graph.close()


def test_scaffold_nodes_can_be_added_moved_and_retired(cg_home):
    folder = write_graph()
    graph = open_on_disk()
    edit(
        folder / "scaffold.yaml",
        "      - {id: glossary,    name: Glossary,    type: area}\n",
        "      - {id: archive, name: Archive, type: area, children: [{id: glossary, name: Glossary, type: area}]}\n",
    )
    report = graph.reload()
    assert report.created == ["archive"] and report.moved == ["glossary"]
    assert graph.store.get_node("glossary").parent == "archive"
    edit(folder / "scaffold.yaml", "      - {id: decisions,   name: Decisions,   type: area}\n", "")
    edit(folder / "ontology.yaml", "anchor: [decisions]", "anchor: [archive]")
    report = graph.reload()
    assert report.removed == ["decisions"] and graph.store.get_node("decisions") is None
    graph.close()


def test_a_scaffold_id_can_adopt_an_existing_node(cg_home):
    folder = write_graph()
    graph = open_on_disk()
    say(graph, "I2 Logistics", "Status", "open", type="initiative")
    edit(
        folder / "scaffold.yaml",
        "{id: initiatives, name: Initiatives, type: area}",
        "{id: initiatives, name: Initiatives, type: area, children: [{id: i2, name: I2 Logistics & Supply, type: initiative}]}",
    )
    report = graph.reload()
    node = graph.store.get_node("i2")
    assert report.adopted == ["i2"] and node.scaffold and node.name == "I2 Logistics & Supply"
    assert len(graph.store.statements_for(["i2"])) == 1
    graph.close()


# --- rule 7: ids with data must not vanish ------------------------------------------


def test_type_in_use_cannot_disappear(cg_home):
    folder = write_graph()
    graph = open_on_disk()
    say(graph, "Anna", "Indentation", "2", type="person")
    say(graph, "Ben", "Indentation", "2", type="person")
    ontology = folder / "ontology.yaml"
    ontology.write_text(
        ontology.read_text()
        .replace("  person:\n    description: A human working on the project.\n    anchor: [team]\n", "")
        .replace("    target: [person]\n", "    target: [term]\n"),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError) as caught:
        graph.reload()
    assert str(caught.value) == "ontology.yaml: types.person: type is missing, but 2 node(s) have it"
    assert "person" in graph.ontology.types  # the last valid state stays active
    assert say(graph, "Cleo", "Indentation", "2", type="person").outcome == "stored"
    graph.close()


def test_scaffold_id_with_data_cannot_disappear(cg_home):
    folder = write_graph()
    graph = open_on_disk()
    say(graph, "Anna", "Indentation", "2", type="person")
    edit(folder / "scaffold.yaml", "      - {id: team,        name: Team,        type: area}\n", "")
    edit(folder / "ontology.yaml", "anchor: [team]", "anchor: [glossary]")
    with pytest.raises(ConfigError) as caught:
        graph.reload()
    assert str(caught.value) == (
        "scaffold.yaml: team: scaffold node is missing, but 1 node(s) and 1 statement(s) or document(s) hang on it"
    )
    assert graph.store.get_node("team") is not None
    graph.close()


def test_scaffold_id_with_only_a_document_cannot_disappear(cg_home):
    folder = write_graph()
    graph = open_on_disk()
    graph.store.put_document(Document("docs/team.md", "Team", "Hello", node="team"), [("", "Hello")])
    edit(folder / "scaffold.yaml", "      - {id: team,        name: Team,        type: area}\n", "")
    edit(folder / "ontology.yaml", "anchor: [team]", "anchor: [glossary]")
    with pytest.raises(ConfigError, match=r"0 node\(s\) and 1 statement\(s\) or document\(s\)"):
        graph.reload()
    graph.close()


# --- last valid state ---------------------------------------------------------------


def test_an_aspect_that_statements_stand_on_does_not_vanish_silently(cg_home):
    folder = write_graph()
    graph = open_on_disk()
    say(graph, None, "Indentation", "2 spaces")
    second = say(graph, "team", "Indentation", "tabs").statement
    say(graph, None, "Cache Layer", "Redis")  # free from the start, and allowed: nothing to say
    assert graph.validate().warnings == [] and graph.warnings() == []

    edit(folder / "ontology.yaml", "  Indentation:\n", "  Indent Style:\n")  # renamed: the statements stay behind
    left = "aspect 'Indentation' is no longer declared in ontology.yaml, but {} active statement(s) were written for it; they count as a free aspect now"
    assert graph.validate().warnings == [left.format(2)]  # said before the files are loaded ...
    graph.reload()
    assert graph.warnings() == [left.format(2)]  # ... and after
    graph.writer.forget(second.id)
    assert graph.warnings() == [left.format(1)]  # only what is active counts
    edit(folder / "ontology.yaml", "  Indent Style:\n", "  Indentation:\n")
    assert graph.validate().warnings == []

    # Where free aspects are rejected, nothing may stand on an aspect that is not declared.
    (folder / "settings.yaml").write_text(SETTINGS.replace("allow_marked", "reject").lstrip(), encoding="utf-8")
    assert graph.validate().warnings == [
        "aspect 'Cache Layer' is not declared in ontology.yaml and free aspects are rejected, but 1 active statement(s) use it"
    ]
    graph.close()


def test_invalid_files_keep_the_last_valid_state_across_restarts(cg_home):
    folder = write_graph()
    graph = open_on_disk()
    graph.close()
    edit(folder / "ontology.yaml", "anchor: [team]", "anchor: [nowhere]")
    reopened = open_on_disk()
    assert [str(p) for p in reopened.load_problems] == [
        "ontology.yaml:34: types.person.anchor[0]: unknown scaffold id 'nowhere'"
    ]
    assert reopened.ontology.types["person"].anchor == ("team",)
    assert say(reopened, "Anna", "Indentation", "2", type="person").node.parent == "team"
    edit(folder / "ontology.yaml", "anchor: [nowhere]", "anchor: [team]")
    reopened.reload()
    assert reopened.load_problems == []
    reopened.close()


def test_a_graph_that_was_never_valid_cannot_be_opened(cg_home):
    write_graph(ontology=ONTOLOGY.replace("anchor: [team]", "anchor: [nowhere]"))
    with pytest.raises(ConfigError, match="unknown scaffold id 'nowhere'"):
        open_on_disk()
    assert not list(paths.data_dir("northstar").glob("*.db-wal"))  # the store was closed again


def test_changed_on_disk_and_validate_do_not_load(cg_home):
    folder = write_graph()
    graph = open_on_disk()
    say(graph, "Anna", "Indentation", "2", type="person")
    assert not graph.changed_on_disk() and graph.validate().ok
    edit(folder / "ontology.yaml", "anchor: [team]", "anchor: [glossary]")
    assert graph.changed_on_disk()
    report = graph.validate()
    assert report.ok and [(n.id, why) for n, why in report.drift] == [("anna", "is anchored at glossary, but sits below 'Team'")]
    assert graph.ontology.types["person"].anchor == ("team",)  # validate did not load anything
    edit(folder / "ontology.yaml", "anchor: [glossary]", "anchor: [nowhere]")
    assert not graph.validate().ok and graph.validate().drift == []
    graph.close()


# --- focus --------------------------------------------------------------------------


@pytest.fixture
def tree(graph):
    """northstar > initiatives > i2 > (s2-1a > story, s2-2); team > (anna, ben); adr under decisions."""
    for node, parent, type_ in (
        ("i2", "initiatives", "initiative"),
        ("s2-1a", "i2", "epic"),
        ("story", "s2-1a", "story"),
        ("s2-2", "i2", "epic"),
        ("i3", "initiatives", "initiative"),
        ("anna", "team", "person"),
        ("ben", "team", "person"),
        ("adr-0040", "decisions", "adr"),
    ):
        graph.store.create_node(Node(node, node.upper(), type_, parent))
    statement = say(graph, "story", "Indentation", "2").statement
    graph.store.add_edge(Edge("story", "OWNED_BY", "anna", statement.id))
    graph.store.add_edge(Edge("adr-0040", "AFFECTS", "s2-1a", statement.id))
    graph.store.add_edge(Edge("s2-2", "OWNED_BY", "ben", statement.id))
    return graph


def test_focus_scope_has_chain_subtree_and_direct_links(tree):
    scope = focus_scope(tree.store, "s2-1a")
    assert scope.chain == ("s2-1a", "i2", "initiatives", "northstar", ROOT_ID)
    assert scope.subtree == {"story"}
    assert scope.linked == {"anna", "adr-0040"}  # one edge away from the focus or its subtree, both directions
    assert not scope.everything
    assert "story" in scope and "anna" in scope and "northstar" in scope
    assert "ben" not in scope and "s2-2" not in scope and "i3" not in scope
    assert scope.chain_distance("s2-1a") == 0 and scope.chain_distance("northstar") == 3
    assert scope.chain_distance("story") is None
    assert scope.nodes == {"s2-1a", "i2", "initiatives", "northstar", ROOT_ID, "story", "anna", "adr-0040"}


def test_focus_on_the_top_covers_everything(tree):
    for focus in (ROOT_ID, "northstar", "unknown-node"):
        scope = focus_scope(tree.store, focus)
        assert scope.everything and "ben" in scope and "anything" in scope
    assert focus_scope(tree.store, "unknown-node").focus == ROOT_ID
    assert not focus_scope(tree.store, "initiatives").everything


def test_default_focus_is_the_single_top_node(tree):
    assert default_focus(tree.store, tree.scaffold) == "northstar"
    assert tree.default_focus() == "northstar"
    tree.store.create_node(Node("other", "Other", "project", ROOT_ID))
    assert default_focus(tree.store) == ROOT_ID


def test_tree_distances(tree):
    assert tree_distance(tree.store, "story", "story") == 0
    assert tree_distance(tree.store, "story", "s2-2") == 3
    assert tree_distance(tree.store, "anna", "story") == 6
    assert common_ancestor_depth(tree.store, "story", "s2-2") == 3  # i2: global > northstar > initiatives > i2
    assert common_ancestor_depth(tree.store, "anna", "story") == 1  # northstar
    assert common_ancestor_depth(tree.store, "s2-1a", "story") == 4  # a node is its own ancestor


def test_graph_path(tree):
    assert tree.path("story") == "Northstar Platform › Initiatives › I2 › S2-1A › STORY"
    assert tree.path("northstar") == "Northstar Platform"
    assert tree.path(ROOT_ID) == "Global" and tree.path("ghost") == "ghost"


# --- vectors ------------------------------------------------------------------------


def test_ensure_vectors_fills_gaps_and_follows_model_changes(cg_home):
    write_graph()
    store = SQLiteStore(":memory:")
    graph = Graph.open("northstar", embedder=None, store=store)
    statement = say(graph, None, "Indentation", "2 spaces").statement
    embedder = HashEmbedder()
    probe = embedder.embed(["Indentation is 2 spaces."])[0]
    assert store.search_vector(probe) == []
    graph.embedder = embedder
    assert graph.ensure_vectors() == 1
    assert store.search_vector(probe)[0].id == statement.id
    assert graph.ensure_vectors() == 0  # nothing left to do

    class Other(HashEmbedder):
        name = "other-384"

        def embed(self, texts):
            return -super().embed(texts)

    graph.embedder = Other()
    assert graph.ensure_vectors() == 1
    assert store.search_vector(-probe)[0].score == pytest.approx(1.0, abs=1e-3)
    graph.close()
