"""Building a graph from a world, through the same path a real session takes.

``run_pipeline`` feeds every utterance to the service exactly as the hook
does: ``Service.prompt`` reads and captures, the write path extracts with the
extraction model, the checker runs when the queue is empty. ``run_truth``
writes the structured truth directly, without any model; it isolates the
read path and is free.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from contextgraph import paths
from contextgraph.config import Behavior
from contextgraph.embedding import Embedder, get_embedder
from contextgraph.graph import Graph
from contextgraph.llm import Llm
from contextgraph.service.core import Service
from contextgraph.writer import Proposal

from . import product
from .catalog import ROOT
from .world import TruthStatement, World

SETTINGS = """\
version: 1
provider: auto
capture: true
free_aspects: allow_marked
focus_mode: soft
injection:
  max_statements: {max_statements}
  min_relevance: {min_relevance}
"""


@dataclass
class Run:
    world: World
    service: Service
    graph: Graph
    #: truth statement id -> ids of the statements its utterance produced
    produced: dict[int, list[int]] = field(default_factory=dict)
    seconds: float = 0.0

    def node_id(self, key: str) -> str | None:
        """The graph's node for a truth node, found the way the product finds nodes."""
        node = self.world.nodes[key]
        if node.role == ROOT:
            return self.graph.default_focus()
        found = self.graph.placer.recognize(node.identifier or node.name, focus=self.graph.default_focus())
        return found.id if found else None

    def close(self) -> None:
        self.service.close()


def prepare(
    world: World,
    home: Path,
    *,
    max_statements: int | None = None,
    min_relevance: float | None = None,
) -> None:
    """Write the world's files into a ContextGraph home and make that home current."""
    os.environ["CG_HOME"] = str(home)
    folder = paths.graph_dir(world.name)
    (folder / "data").mkdir(parents=True, exist_ok=True)
    (folder / "scaffold.yaml").write_text(world.scaffold_yaml, encoding="utf-8")
    (folder / "ontology.yaml").write_text(world.ontology_yaml, encoding="utf-8")
    (folder / "guide.md").write_text(world.guide, encoding="utf-8")
    defaults = Behavior()  # the product's defaults, unless a run asks for something else
    settings = SETTINGS.format(
        max_statements=defaults.max_statements if max_statements is None else max_statements,
        min_relevance=defaults.min_relevance if min_relevance is None else min_relevance,
    )
    (folder / "settings.yaml").write_text(settings, encoding="utf-8")


def open_run(world: World, home: Path, *, llm: Llm | None = None, embedder: Embedder | None = None, **settings) -> Run:
    """Open (or reopen) the graph of a world in a home."""
    prepare(world, home, **settings)
    service = Service(embedder=embedder or get_embedder(), llm=llm or product.llm(), background=False)
    return Run(world, service, service.graph(world.name))


def _total(graph: Graph) -> int:
    counts = graph.store.counts()
    return sum(value for key, value in counts.items() if key.startswith("statements_"))


def run_pipeline(
    world: World,
    home: Path,
    *,
    llm: Llm | None = None,
    embedder: Embedder | None = None,
    progress: Callable[[int, int], None] | None = None,
    limit: int | None = None,
) -> Run:
    """Say everything in the world to the service, in order, as its authors would.

    ``limit`` stops after that many utterances: a trial of the machinery, not a measurement.
    """
    run = open_run(world, home, llm=llm, embedder=embedder)
    service, graph = run.service, run.graph
    started = time.time()
    statements = world.statements[:limit]
    for index, statement in enumerate(statements):
        session = service.session(f"eval-{statement.author}")
        if session.graph != world.name:
            service.bind(session, world.name)
        session.author = statement.author
        session.focus = run.node_id(statement.focus) if statement.focus else None
        before = _total(graph)
        service.prompt(session, statement.utterance)
        service.drain(check=True)
        run.produced[statement.id] = list(range(before + 1, _total(graph) + 1))
        if progress:
            progress(index + 1, len(statements))
    run.seconds = time.time() - started
    return run


def truth_proposal(world: World, statement: TruthStatement) -> Proposal:
    node = world.nodes[statement.node]
    if statement.implicit:
        path: tuple[str, ...] = ()
    elif statement.introduce and not node.orphan and node.parent and world.nodes[node.parent].role != ROOT:
        path = (world.nodes[node.parent].name, node.name)
    else:
        path = (node.name,)
    return Proposal(
        aspect=statement.aspect,
        value=statement.value,
        text=f"{node.name}: {statement.aspect} is {statement.value}.",
        node=path if node.role != ROOT else (),
        type=node.type if node.role != ROOT else None,
        kind=statement.kind,
        activity=statement.activity,
        revision=statement.revision or statement.state,
    )


def run_truth(world: World, home: Path, *, embedder: Embedder | None = None, **settings) -> Run:
    """Write the structured truth through the deterministic write path. No model involved."""
    run = open_run(world, home, embedder=embedder, **settings)
    graph = run.graph
    started = time.time()
    for statement in world.statements:
        focus = (run.node_id(statement.focus) if statement.focus else None) or graph.default_focus()
        before = _total(graph)
        graph.writer.write(truth_proposal(world, statement), source="extraction", author=statement.author, focus=focus)
        run.produced[statement.id] = list(range(before + 1, _total(graph) + 1))
    run.seconds = time.time() - started
    return run
