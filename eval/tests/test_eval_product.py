"""Where the evaluation leans on the inside of the product."""

from __future__ import annotations

import json
import os

from cgeval import product

from contextgraph import llm as product_llm
from contextgraph.llm import Llm
from contextgraph.model import Conflict


def _answering(command, prompt, environment, timeout):
    return 0, json.dumps({"type": "result", "is_error": False, "result": "an answer", "total_cost_usd": 0.0}), ""


def _old_answers(folder, count: int) -> list[str]:
    folder.mkdir(parents=True)
    for number in range(count):
        path = folder / f"old-{number}.json"
        path.write_text(json.dumps({"model": "m", "text": f"answer {number}"}), encoding="utf-8")
        os.utime(path, (1000 + number, 1000 + number))
    return sorted(path.name for path in folder.iterdir())


def test_the_evaluation_never_drops_a_cached_answer(tmp_path, monkeypatch):
    # The product bounds its cache: the first new answer of a process removes the oldest ones beyond
    # the bound. For the evaluation every one of them is part of a measurement that is to be repeatable.
    monkeypatch.setattr(product_llm, "_CACHE_LIMIT", 3)
    monkeypatch.setattr(product_llm, "_run_cli", _answering)
    _old_answers(tmp_path / "product", 5)
    Llm(cache_dir=tmp_path / "product").ask("a new question", system="s", model="m", environment={})
    assert len(list((tmp_path / "product").iterdir())) == 3  # what the product does with its own cache

    recorded = _old_answers(tmp_path / "evaluation", 5)
    product.llm(tmp_path / "evaluation").ask("a new question", system="s", model="m", environment={})
    kept = sorted(path.name for path in (tmp_path / "evaluation").iterdir())
    assert set(recorded) <= set(kept) and len(kept) == 6


def test_a_conflict_a_person_decided_is_told_from_one_the_write_path_closed():
    def conflict(status: str, note: str) -> Conflict:
        return Conflict(id=1, kind="contradiction", statements=(1, 2), status=status, note=note)

    assert product.decided_by_a_person(conflict("resolved", "decided by dana"))
    assert not product.decided_by_a_person(conflict("resolved", "settled by #7"))
    assert not product.decided_by_a_person(conflict("resolved", "two values without an explicit change"))
    assert not product.decided_by_a_person(conflict("open", "decided by dana"))
