"""The document layer, measured on notes made of a world's own utterances.

Nothing in the worlds is a document, so the sections, their ranking and the
DOCUMENTS block of an injection were covered by unit tests only. This measure
gives the layer something to find without writing new material: every node
gets one notes document made of what was said about it - the world's
utterances, written by the stronger model, grouped under who said them. Each
direct question of the world then has exactly one section that holds its answer.

Measured, for a session without a focus: is that section among the sections the
read path offers for the question (at most three, one per document)? Once with
every document assigned to its node, once with no document assigned to anything,
so that only the text can find it. And: how many of the prompts that have
nothing to do with the project are offered a section.

What this is not: documents as teams write them. The notes are short, each
sentence states one fact, and question and answer were phrased from the same
fact - by a model, without seeing each other, but closer than a real question
is to a real handbook. It is a first measurement of the layer, not its acceptance.
"""

from __future__ import annotations

from pathlib import Path

from contextgraph.documents import write_document
from contextgraph.embedding import Embedder

from .catalog import ROOT
from .measure import NOISE_PROMPTS
from .pipeline import Run, run_truth
from .stats import proportion
from .world import World

VARIANTS = ("assigned to their node", "assigned to nothing")


def notes(world: World) -> dict[str, str]:
    """document key -> Markdown: one document per node, one section per speaker."""
    said: dict[str, dict[str, list[str]]] = {}
    for statement in world.statements:
        said.setdefault(statement.node, {}).setdefault(statement.author, []).append(statement.utterance)
    documents = {}
    for node, by_author in said.items():
        parts = [f"# Notes on {world.nodes[node].name}"]
        for author, utterances in by_author.items():
            parts += [f"## {author}", *utterances]
        documents[f"notes/{node}.md"] = "\n\n".join(parts) + "\n"
    return documents


def write_notes(run: Run, *, assigned: bool) -> int:
    """Store the notes in the graph of a run. Returns the number of sections."""
    sections = 0
    for key, text in notes(run.world).items():
        node = run.world.nodes[key.removeprefix("notes/").removesuffix(".md")]
        # What is said about the whole project belongs to no node in particular.
        where = run.node_id(node.key) if assigned and node.role != ROOT else None
        sections += write_document(run.graph, key, text, node=where or "", author="team").sections
    return sections


def variant(world: World, home: Path, *, assigned: bool, embedder: Embedder | None = None) -> dict:
    """The truth graph of a world with its notes, and what the read path offers for each question."""
    run = run_truth(world, home, embedder=embedder)
    try:
        sections = write_notes(run, assigned=assigned)
        reader = run.service.reader(run.graph)
        offered_at_all = document = found = first = 0
        for question in world.questions:
            truth = world.statement(question.statement)
            offered = [section for section, _ in reader.read(question.text).sections]
            right_document = [section.document == f"notes/{truth.node}.md" for section in offered]
            holds = [right and truth.utterance in section.text for right, section in zip(right_document, offered, strict=True)]
            offered_at_all += bool(offered)
            document += any(right_document)
            found += any(holds)
            first += bool(holds) and holds[0]
        noise = sum(bool(reader.read(prompt).sections) for prompt in NOISE_PROMPTS)
        asked = len(world.questions)
        return {
            "documents": run.graph.store.counts()["documents"],
            "sections": sections,
            # One section per document is offered. The right document with another of its
            # sections still leads to the answer - the session can open it - but does not show it.
            "answer_document_offered": proportion(document, asked),
            "answer_section_offered": proportion(found, asked),
            "answer_section_offered_first": proportion(first, asked),
            "questions_offered_any_section": proportion(offered_at_all, asked),
            "noise_prompts_offered_a_section": proportion(noise, len(NOISE_PROMPTS)),
        }
    finally:
        run.close()


def measure(world: World, home: Path, embedder: Embedder | None = None) -> dict:
    return {
        "world": world.name,
        "what": "one notes document per node, made of the world's utterances; counted is whether the section that "
        "holds the answer is among the sections offered for a direct question (session without a focus)",
        "questions": len(world.questions),
        **{name: variant(world, home / str(index), assigned=index == 0, embedder=embedder) for index, name in enumerate(VARIANTS)},
    }


def show(result: dict) -> None:
    def line(counted: dict) -> str:
        low, high = counted["ci95"]
        return f"{counted['share']:.1%} ({counted['count']} of {counted['of']}) [{low:.1%} .. {high:.1%}]"

    print(f"\n{result['world']}: documents made of the utterances, {result['questions']} questions")
    for name in VARIANTS:
        row = result[name]
        print(f"  documents {name}: {row['documents']} documents, {row['sections']} sections")
        print(f"    the document that holds the answer is offered      {line(row['answer_document_offered'])}")
        print(f"    with the section that holds it                     {line(row['answer_section_offered'])}")
        print(f"    ... as the first section offered                   {line(row['answer_section_offered_first'])}")
        print(f"    prompts without project content offered a section  {line(row['noise_prompts_offered_a_section'])}")
