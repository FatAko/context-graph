"""Text in any script: comparison keys, slots, node names and search - and Latin keys exactly as 1.0 wrote them."""

from __future__ import annotations

import random
import re
import unicodedata

import pytest

from contextgraph.activity import ActivityEstimator
from contextgraph.config import load_graph_files
from contextgraph.model import StatementDraft
from contextgraph.reader import Reader
from contextgraph.recognition import Recognizer
from contextgraph.text import (
    compare_values,
    match_key,
    norm,
    norm_value,
    number_key,
    slugify,
    tokens,
    typed_value_key,
)
from contextgraph.writer import Proposal
from helpers import ONTOLOGY, write_graph

#: Per script: two values for one slot, two aspect names, a node name, and a sentence with a word to search for.
SCRIPTS = {
    "cyrillic": ("четыре пробела", "табы", "Отступы", "Язык комментариев", "Импортёр", "Отступы делаем табами.", "табами"),
    "greek": ("τέσσερα κενά", "στηλοθέτες", "Εσοχή", "Γλώσσα σχολίων", "Εισαγωγέας", "Η εσοχή γίνεται με στηλοθέτες.", "στηλοθέτες"),
    "chinese": ("四个空格", "制表符", "缩进", "注释语言", "导入器", "缩进 使用 制表符。", "制表符"),
    "japanese": ("スペース4つ", "タブ", "インデント", "コメントの言語", "インポーター", "インデント には タブ を使う。", "タブ"),
    "arabic": ("أربع مسافات", "علامات الجدولة", "المسافة البادئة", "لغة التعليقات", "المستورد", "نستخدم علامات الجدولة للمسافة البادئة.", "الجدولة"),
}
by_script = pytest.mark.parametrize("script", SCRIPTS)


def say(graph, node, aspect, value, text=None, *, source="extraction", **more):
    proposal = Proposal(aspect=aspect, value=value, text=text or f"{aspect}: {value}.", node=(node,) if node else (), **more)
    return graph.writer.write(proposal, source=source, focus=graph.default_focus(), author="tester")


# --- keys ------------------------------------------------------------------------------


@by_script
def test_every_script_has_keys(script):
    first, second, aspect, other_aspect, node, _, _ = SCRIPTS[script]
    for different in ((first, second), (aspect, other_aspect)):
        keys = [norm(text) for text in different]
        assert all(keys) and keys[0] != keys[1]
        assert [norm_value(text) for text in different] == keys and [match_key(text) for text in different] == keys
    assert norm(f"  «{first.upper()}»!  ") == norm(first)  # case, punctuation and spacing do not count, in any script
    assert tokens(f"{first}, {second}") == [*norm(first).split(), *norm(second).split()]
    assert compare_values(norm_value(first), norm_value(second)) == "different"
    assert re.fullmatch(r"node-[0-9a-f]{8}", slugify(node))  # ids stay ASCII; the name is what finds the node again


def test_mixed_text_keeps_every_part():
    assert (norm("4 пробела"), norm("4 таба")) == ("4 пробела", "4 таба")
    assert number_key("4 пробела") == "4 пробела" and typed_value_key("١٢ يوما", "number") == "12 يوما"
    assert norm("PostgreSQL 16 для отчётов") == "postgresql 16 для отчётов"
    assert slugify("Импортёр v2") == "v2"


def test_letters_that_differ_by_a_mark_stay_apart_outside_latin():
    """Accents fold in Latin text. Elsewhere a mark often makes another letter: か is not が, и is not й."""
    assert len({norm("バス"), norm("パス"), norm("ハス")}) == 3
    assert norm("мой") != norm("мои") and norm("की") != norm("कि") != norm("क")
    assert norm("한국어") == "한국어" and norm("ภาษาไทย") == "ภาษาไทย"  # nothing is cut out of a word
    assert norm("Müller café naïve") == "muller cafe naive"


def test_digits_of_any_script_are_digits():
    assert norm("٣ أيام") == "3 أيام" and norm("３ 日") == "3 日" and norm("३ दिन") == "3 दिन"


def norm_1_0(text: object) -> str:
    """``text.norm`` as ContextGraph 1.0 shipped it: the form of every key in an existing database."""
    raw = str(text or "").casefold().replace("ß", "ss")
    decomposed = unicodedata.normalize("NFKD", raw)
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"[^0-9a-z]+", " ", plain).strip()


def _of_another_script(character: str) -> bool:
    """What may get a key it did not have: a letter or digit beyond the Latin blocks that is no Latin letter."""
    folded = unicodedata.normalize("NFKD", character.casefold()) if character != "µ" else ""
    return any(
        ord(ch) >= 0x370
        and (unicodedata.category(ch)[0] == "L" or unicodedata.category(ch) in ("Nd", "Nl"))
        and not unicodedata.name(ch, "").startswith("LATIN")
        for ch in folded
    )


def test_keys_of_latin_text_are_exactly_what_1_0_wrote():
    """Existing databases hold keys of Latin-script text. Not one of them may change."""
    characters = [chr(code) for code in range(0x20, 0x3000) if unicodedata.category(chr(code)) not in ("Cn", "Cs")]
    characters += [chr(code) for code in (*range(0xA720, 0xA800), *range(0xFB00, 0xFB07), *range(0xFF00, 0xFF60), *range(0x1F300, 0x1F650))]
    latin = [ch for ch in characters if not _of_another_script(ch)]
    foreign = [ch for ch in characters if _of_another_script(ch)]
    # What counts as another script is no Latin letter and lies beyond the Latin blocks - but for the
    # iota that Greek writes below a letter, which sits among the combining marks.
    assert not [ch for ch in foreign if unicodedata.name(ch, "").startswith("LATIN")]
    assert [ch for ch in foreign if ord(ch) < 0x370] == ["\u0345"]
    assert {"ø", "ł", "æ", "ß", "ẞ", "ı", "µ", "é", "ü", "–", "’", "…", "€", "²", "½", "™", "❶", "🙂"} <= set(latin)
    assert len(latin) > 4000 and len(foreign) > 3000
    for ch in latin:  # each on its own and inside a word
        for sample in (ch, f"a{ch}b", f"x {ch}{ch} 9"):
            assert norm(sample) == norm_1_0(sample), (sample, hex(ord(ch)))
    rng = random.Random(1)
    words = ["Søren", "Łukasz", "Müller", "naïve", "E-4711", "S2.1A", "max_retry", "PostgreSQL 16", "50 µm", "CO₂", "Straße", "İstanbul", "ǅ"]
    for _ in range(20_000):
        sample = "".join(rng.choice([rng.choice(words), rng.choice(latin), " "]) for _ in range(rng.randint(1, 8)))
        assert norm(sample) == norm_1_0(sample), sample


# --- slots -----------------------------------------------------------------------------


@by_script
def test_two_values_on_a_single_valued_slot_are_a_conflict_not_a_duplicate(graph, script):
    first, second, *_ = SCRIPTS[script]
    one = say(graph, None, "Indentation", first)
    two = say(graph, None, "Indentation", second)
    assert (one.outcome, two.outcome) == ("stored", "conflict") and one.statement.value_key != two.statement.value_key
    again = say(graph, None, "Indentation", f"{first.upper()}!")
    assert again.outcome == "merged" and again.merged_into == one.statement.id
    for value in (first, second):  # multi-valued: both hold
        assert say(graph, None, "Forbidden Library", value).outcome == "stored"


@by_script
def test_aspects_with_different_names_are_different_slots(graph, script):
    value, _, aspect, other_aspect, *_ = SCRIPTS[script]
    one = say(graph, None, aspect, value)
    two = say(graph, None, other_aspect, value)
    same = say(graph, None, f"{aspect.upper()}", value)
    assert (one.outcome, two.outcome, same.outcome) == ("stored", "stored", "merged")
    assert one.statement.slot != two.statement.slot and one.statement.slot == same.statement.slot
    assert [s.id for s in graph.store.statements_for(["northstar"], aspect=aspect)] == [one.statement.id]
    assert sorted(use.statements for use in graph.store.aspect_usage()) == [1, 1]


def test_a_value_without_any_letter_or_digit_is_compared_as_it_is_written(graph):
    """A key that is empty says nothing: "✓" and "✗" are not the same value because neither has one."""
    yes = say(graph, None, "Indentation", "✓")
    no = say(graph, None, "Indentation", "✗")
    assert (yes.statement.value_key, yes.outcome, no.outcome) == ("", "stored", "conflict")
    assert say(graph, None, "Indentation", " ✓ ").outcome == "merged"


def test_a_statement_that_1_0_stored_without_a_key_is_still_recognized(graph):
    draft = StatementDraft(node="northstar", aspect="Indentation", value="табы", value_key="", text="Отступы: табы.", cardinality="single")
    old = graph.store.add_statement(draft)
    assert say(graph, None, "Indentation", "Табы").merged_into == old.id
    assert say(graph, None, "Indentation", "пробелы").outcome == "conflict"


def test_the_ontology_may_name_aspects_in_any_script(cg_home):
    declared = ONTOLOGY.replace("  Indentation:\n", "  Отступы:\n").replace("  Deadline:\n", "  缩进:\n")
    write_graph(ontology=declared.replace("done: [done, closed, resolved, accepted]", "done: [done, closed, готово]"))
    ontology = load_graph_files("northstar").ontology
    assert ontology.aspect("отступы").cardinality == "single" and ontology.aspect("缩进").value_type == "date"
    assert ontology.aspect("Язык") is None and ontology.lifecycle_state("ГОТОВО") == "done"


# --- nodes -----------------------------------------------------------------------------


@by_script
def test_a_node_is_found_again_by_its_name(graph, script):
    value, other, _, _, name, *_ = SCRIPTS[script]
    first = say(graph, name, "Forbidden Library", value, type="term")
    second = say(graph, name, "Forbidden Library", other)
    assert first.created_nodes and not second.created_nodes and second.node.id == first.node.id
    assert [n.id for n in graph.store.nodes() if n.name == name] == [first.node.id]
    assert graph.placer.recognize(name.upper()).id == first.node.id
    assert graph.store.lookup([match_key(name)])[match_key(name)][0].id == first.node.id
    graph.store.update_node(first.node.id, aliases=[f"{name} 2"])
    assert graph.placer.recognize(f"{name} 2").id == first.node.id
    prompt = f"{value} {name}: {other}?"
    assert [n.id for n in Recognizer(graph.store, graph.ontology).recognize(prompt).nodes] == [first.node.id]


def test_a_short_name_in_a_script_without_capitals_is_a_name(graph):
    """Capitals tell "UI" from "ui"; a script that has none cannot be asked for them."""
    person = say(graph, "张伟", "Forbidden Library", "x", type="person").node
    recognizer = Recognizer(graph.store, graph.ontology)
    assert [n.id for n in recognizer.recognize("请 张伟 检查导入").nodes] == [person.id]
    say(graph, "UI", "Definition", "user interface", type="term")
    assert recognizer.recognize("the ui is slow, ask 42").nodes == []  # unchanged for Latin text and numbers


# --- search ----------------------------------------------------------------------------


@by_script
def test_full_text_search_finds_words_of_every_script(graph, script):
    value, _, aspect, _, _, sentence, word = SCRIPTS[script]
    statement = say(graph, None, aspect, value, sentence, kind="rule", activity="code").statement
    assert [hit.id for hit in graph.store.search_text(word)] == [statement.id]
    assert graph.store.contains_phrase(word) and not graph.store.contains_phrase(f"{word} {word} {word}")
    total, frequency = graph.store.term_statistics(tokens(word))
    assert total == 1 and set(frequency.values()) == {1}
    reading = Reader(graph).read(f"{word}?")
    assert [scored.statement.id for scored in reading.statements] == [statement.id]


@pytest.mark.parametrize(
    ("prompt", "question"),
    [("谁负责导入器？", True), ("من يملك المستورد؟", True), ("Кто отвечает за импортёр?", True), ("Добавь повторные попытки в импортёр", False)],
)
def test_a_prompt_in_another_script_is_work_unless_it_asks(prompt, question):
    intent = ActivityEstimator().estimate(prompt)
    assert (intent.question, intent.work_order) == (question, not question)
    assert intent.weights == ({} if question else {"code": 1.0, "design": 0.7})
