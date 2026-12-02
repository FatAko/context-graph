"""One open graph: what opening it leaves behind when it fails; its vectors - what is embedded when,
and what that costs while there is nothing to do; and where the write path and the store have to
agree on the form of a value that names nodes."""

from __future__ import annotations

import sqlite3

import pytest

from contextgraph import graph as graph_module
from contextgraph.config import ConfigError
from contextgraph.documents import write_document
from contextgraph.embedding import EmbeddingUnavailable, HashEmbedder
from contextgraph.graph import Graph
from contextgraph.model import reference_key
from contextgraph.slots import relate
from contextgraph.store import SQLiteStore
from contextgraph.writer import Proposal
from helpers import write_graph


class Recording(HashEmbedder):
    """The offline embedder, noting every text it is given. It can be away like a model that still loads."""

    def __init__(self) -> None:
        super().__init__()
        self.ready = True
        #: With a number: the model goes away after so many more calls.
        self.calls_left: int | None = None
        self.embedded: list[str] = []

    def embed(self, texts):
        if not self.ready or self.calls_left == 0:
            raise EmbeddingUnavailable("the model is still loading")
        if self.calls_left is not None:
            self.calls_left -= 1
        self.embedded += list(texts)
        return super().embed(texts)


class Negated(Recording):
    """Another model of the same size: what it finds alike, the first one finds opposite."""

    name = "negated-384"

    def embed(self, texts):
        return -super().embed(texts)


class Wide(Recording):
    """A model whose vectors have another dimension."""

    name = "wide-768"
    dim = 768


@pytest.fixture
def embedder() -> Recording:
    return Recording()


@pytest.fixture
def graph(cg_home, embedder):
    write_graph()
    opened = Graph.open("northstar", embedder=embedder, store=SQLiteStore(":memory:"))
    yield opened
    opened.close()


def on_disk(embedder) -> Graph:
    """The graph in its file, so that it can be closed and opened again - with another model, for one."""
    return Graph.open("northstar", embedder=embedder)


def say(graph: Graph, aspect: str, value: str, text: str):
    proposal = Proposal(aspect=aspect, value=value, text=text)
    return graph.writer.write(proposal, source="extraction", focus=graph.default_focus()).statement


def without_vector(graph: Graph) -> list[int]:
    return [statement.id for statement in graph.store.missing_vectors(100)[0]]


# --- opening -------------------------------------------------------------------------


def is_closed(store: SQLiteStore) -> bool:
    try:
        store.counts()
    except sqlite3.ProgrammingError:  # "Cannot operate on a closed database."
        return True
    return False


@pytest.mark.parametrize("own_store", [True, False], ids=["a store it was given", "the store it opened itself"])
def test_a_graph_that_fails_to_open_closes_its_store_whatever_went_wrong(cg_home, monkeypatch, own_store):
    """Not only invalid files end an open half way; the file must not stay open - and held - after any of it."""
    write_graph()
    opened: list[SQLiteStore] = []

    def remembering(path):
        opened.append(SQLiteStore(path))
        return opened[-1]

    def broken(scaffold, store):
        raise RuntimeError("the scaffold could not be brought into the store")

    monkeypatch.setattr(graph_module, "SQLiteStore", remembering)
    monkeypatch.setattr(graph_module, "sync_scaffold", broken)
    given = None if own_store else remembering(":memory:")
    with pytest.raises(RuntimeError, match="scaffold could not"):
        Graph.open("northstar", store=given)
    assert len(opened) == 1 and is_closed(opened[0])


def test_invalid_files_without_an_earlier_valid_state_close_the_store_too(cg_home):
    write_graph(ontology="version: 1\ntypes: {}\naspects: {}\nnonsense: true\n")
    store = SQLiteStore(":memory:")
    with pytest.raises(ConfigError):
        Graph.open("northstar", store=store)
    assert is_closed(store)


# --- the idle check ----------------------------------------------------------------


def test_with_nothing_to_embed_the_vector_check_reads_no_statement(graph, embedder, monkeypatch):
    """The service asks every open graph every few seconds, holding the lock every reader needs."""
    say(graph, "Indentation", "2 spaces", "We indent with two spaces.")
    write_document(graph, "docs/deploy.md", "# Deploy\nDeploy with the pipeline only.")
    assert graph.ensure_vectors() == 0
    embedder.embedded.clear()

    def forbidden(*args, **kwargs):
        raise AssertionError("the idle vector check must not load statements or sections")

    for reader in ("statements_for", "get_statements", "list_documents", "sections_of", "get_sections", "similarities"):
        monkeypatch.setattr(graph.store, reader, forbidden)
    assert graph.ensure_vectors() == 0 and embedder.embedded == []


def test_only_what_has_no_vector_is_embedded(graph, embedder):
    """Not every section again because one statement was written while the model was away."""
    kept = say(graph, "Indentation", "2 spaces", "We indent with two spaces.")
    write_document(graph, "docs/deploy.md", "# Deploy\nDeploy with the pipeline only.")
    embedder.ready = False
    late = say(graph, "Forbidden Library", "requests", "Never use requests here.")
    write_document(graph, "docs/rollback.md", "# Rollback\nRoll back with make rollback.")
    assert graph.ensure_vectors() == 0  # still away: nothing can be done yet, and nothing breaks
    embedder.ready = True
    embedder.embedded.clear()

    assert graph.ensure_vectors() == 2
    assert embedder.embedded == ["Never use requests here.", "Rollback: Roll back with make rollback."]
    found = graph.store.search_vector(embedder.embed(["Never use requests here."])[0])
    assert found[0].id == late.id and {hit.id for hit in found} == {kept.id, late.id}
    assert len(graph.store.search_documents(vector=embedder.embed(["rollback"])[0])) == 2
    assert graph.ensure_vectors() == 0


def test_a_model_that_goes_away_in_the_middle_keeps_what_was_done(graph, embedder, monkeypatch):
    monkeypatch.setattr(graph_module, "_BATCH", 2)
    embedder.ready = False
    written = [say(graph, "Forbidden Library", f"lib{n}", f"Never use library number{n}.") for n in range(5)]
    embedder.ready, embedder.calls_left = True, 2
    assert graph.ensure_vectors() == 4 and without_vector(graph) == [written[4].id]
    embedder.calls_left = None
    assert graph.ensure_vectors() == 1 and without_vector(graph) == []


def test_statements_that_are_not_active_get_their_vector_too(graph, embedder):
    """One that returns to active must be searchable at once - with a vector of the model in use."""
    embedder.ready = False
    first = say(graph, "Indentation", "2 spaces", "We indent with two spaces.")
    duplicate = say(graph, "Indentation", "2 spaces", "Two spaces is our indentation.")
    assert duplicate.status == "merged"
    embedder.ready = True
    assert graph.ensure_vectors() == 2
    graph.store.set_status(duplicate.id, "active")
    found = graph.store.search_vector(embedder.embed([duplicate.text])[0])
    assert found[0].id == duplicate.id and found[0].score == pytest.approx(1.0, abs=1e-3)
    assert {hit.id for hit in found} == {first.id, duplicate.id}


def test_a_statement_checked_without_its_vector_is_queued_again_when_the_vector_arrives(graph, embedder):
    """While the model loads - minutes on the first start - the checker finds no neighbour by meaning."""
    embedder.ready = False
    blind = say(graph, "Forbidden Library", "requests", "Never use requests here.")
    twin = say(graph, "Forbidden Library", "requests", "Requests must not be used.")
    assert twin.status == "merged"
    graph.store.finish_check(blind.id)  # the checker has been there, with nothing to compare
    assert graph.store.pending_checks() == []
    embedder.ready = True
    assert graph.ensure_vectors() == 2
    assert graph.store.pending_checks() == [blind.id]  # the twin is not active: nothing to check there
    graph.store.finish_check(blind.id)
    assert graph.ensure_vectors() == 0 and graph.store.pending_checks() == []


# --- another model -------------------------------------------------------------------


def test_after_a_model_change_everything_is_embedded_again_also_what_is_not_active(cg_home):
    """A statement that returns later must not come back with a vector of the model before."""
    write_graph()
    graph = on_disk(Recording())
    rejected = say(graph, "Indentation", "2 spaces", "We indent with two spaces.")
    active = say(graph, "Forbidden Library", "requests", "Never use requests here.")
    write_document(graph, "docs/deploy.md", "# Deploy\nDeploy with the pipeline only.")
    graph.store.set_status(rejected.id, "rejected")
    graph.close()

    new_model = Negated()
    graph = on_disk(new_model)
    assert graph.ensure_vectors() == 3
    assert new_model.embedded == [rejected.text, active.text, "Deploy: Deploy with the pipeline only."]
    assert graph.ensure_vectors() == 0
    graph.store.set_status(rejected.id, "active")
    as_the_new_model_sees_it = new_model.embed([rejected.text])[0]
    assert graph.store.similarities(as_the_new_model_sees_it, [rejected.id])[rejected.id] == pytest.approx(1.0, abs=1e-3)
    about_deploying = new_model.embed(["Deploy: Deploy with the pipeline only."])[0]
    assert graph.store.search_documents(vector=about_deploying)[0].score == pytest.approx(1.0, abs=1e-3)
    graph.close()

    same_model = Negated()
    graph = on_disk(same_model)  # nothing is dropped, nothing embedded
    assert without_vector(graph) == [] and graph.ensure_vectors() == 0 and same_model.embedded == []
    assert graph.store.similarities(as_the_new_model_sees_it, [rejected.id])[rejected.id] == pytest.approx(1.0, abs=1e-3)
    graph.close()


def test_stale_vectors_are_gone_as_soon_as_the_graph_is_opened_with_another_model(cg_home):
    """The new model may take minutes to load. Until then nothing may be compared with the old vectors."""
    write_graph()
    old_model = Recording()
    graph = on_disk(old_model)
    statement = say(graph, "Indentation", "2 spaces", "We indent with two spaces.")
    as_the_old_model_saw_it = old_model.embed([statement.text])[0]
    assert graph.store.search_vector(as_the_old_model_saw_it)[0].id == statement.id
    graph.close()

    new_model = Negated()
    new_model.ready = False
    graph = on_disk(new_model)
    assert graph.store.search_vector(as_the_old_model_saw_it) == []
    assert graph.store.similarities(as_the_old_model_saw_it, [statement.id]) == {}
    assert graph.ensure_vectors() == 0 and without_vector(graph) == [statement.id]
    assert [hit.id for hit in graph.store.search_text("indent spaces")] == [statement.id]  # full text carries on
    new_model.ready = True
    assert graph.ensure_vectors() == 1
    assert graph.store.search_vector(new_model.embed([statement.text])[0])[0].score == pytest.approx(1.0, abs=1e-3)
    graph.close()


def test_a_model_change_queues_no_check_for_what_was_compared_under_the_old_model(cg_home, monkeypatch):
    """Ten thousand statements get a new vector then. None of them is news to the checker - except
    what was written while the new model was still loading. A restart in the middle changes nothing."""
    monkeypatch.setattr(graph_module, "_BATCH", 1)
    write_graph()
    graph = on_disk(Recording())
    compared = [say(graph, "Forbidden Library", f"lib{n}", f"Never use library number{n}.") for n in range(3)]
    for statement in compared:
        graph.store.finish_check(statement.id)
    graph.close()

    loading = Negated()
    loading.ready = False
    graph = on_disk(loading)
    blind = say(graph, "Forbidden Library", "requests", "Never use requests here.")
    graph.store.finish_check(blind.id)
    loading.ready, loading.calls_left = True, 2
    assert graph.ensure_vectors() == 2 and graph.store.pending_checks() == []
    graph.close()  # stopped half way

    graph = on_disk(Negated())
    assert graph.ensure_vectors() == 2 and without_vector(graph) == []
    assert graph.store.pending_checks() == [blind.id]
    graph.close()


def test_a_model_of_another_dimension_can_take_over(cg_home):
    """It used to make every write fail: the index only took vectors of the size it was built for."""
    write_graph()
    graph = on_disk(Recording())
    old = say(graph, "Indentation", "2 spaces", "We indent with two spaces.")
    write_document(graph, "docs/deploy.md", "# Deploy\nDeploy with the pipeline only.")
    graph.close()

    wide = Wide()
    graph = on_disk(wide)
    new = say(graph, "Forbidden Library", "requests", "Never use requests here.")
    assert wide.embed([new.text]).shape == (1, 768)
    assert [hit.id for hit in graph.store.search_vector(wide.embed([new.text])[0])] == [new.id]
    assert graph.ensure_vectors() == 2
    assert [hit.id for hit in graph.store.search_vector(wide.embed([old.text])[0])] == [old.id, new.id]
    assert len(graph.store.search_documents(vector=wide.embed(["deploy pipeline"])[0])) == 1
    graph.close()


# --- values that name nodes ----------------------------------------------------------


def write(graph: Graph, **proposal):
    return graph.writer.write(Proposal(**proposal), source="human", focus=graph.default_focus()).statement


def test_the_write_path_keys_a_reference_value_the_way_the_store_rewrites_it(graph):
    """``merge_node`` rewrites these keys. Its idea of their form and the writer's must not drift apart."""
    owned = write(graph, aspect="Owner", value="Anna Müller", text="Anna Müller owns the platform.")
    assert owned.value_key == reference_key(["anna-muller"]) == "anna-muller"
    write(graph, aspect="Status", value="open", text="S1.1 is open.", node=("S1.1 Login",), type="epic")
    write(graph, aspect="Status", value="open", text="S1.2 is open.", node=("S1.2 Logout",), type="epic")
    several = write(graph, aspect="Affects", value="S1.2 and S1.1", text="ADR-0001 affects S1.2 and S1.1.", node=("ADR-0001 Sessions",))
    assert several.value_key == reference_key(["s1-2", "s1-1"]) == "s1-1|s1-2"


def test_two_names_of_one_person_stop_contradicting_once_their_nodes_are_merged(graph):
    """What the merge is for: 'Anna' and 'Anna Müller' as owners of one thing were two values."""
    short = write(graph, aspect="Owner", value="Anna", text="Anna owns the platform.")
    full = write(graph, aspect="Owner", value="Anna Müller", text="Anna Müller owns the platform.")
    assert (short.value_key, full.value_key) == ("anna", "anna-muller")
    assert relate(full, short, graph.ontology, "reference") == "contradicts"

    references = [aspect.name for aspect in graph.ontology.aspects.values() if aspect.value_type == "reference"]
    person = graph.store.merge_node("anna", "anna-muller", by="Dana", reference_aspects=references)
    short, full = graph.store.get_statements([short.id, full.id])
    assert person.aliases == ("Anna",) and (short.value_key, full.value_key) == ("anna-muller", "anna-muller")
    assert relate(full, short, graph.ontology, "reference") == "duplicate"
    owners = [(edge.source, edge.type, edge.target) for edge in graph.store.edges_of(["anna-muller"])]
    assert owners == [("northstar", "OWNED_BY", "anna-muller")] * 2  # one edge per statement, both to the one person
