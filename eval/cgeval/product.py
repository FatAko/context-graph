"""The few places where the evaluation leans on the inside of the product.

Everything else in ``cgeval`` drives the product through the doors its own
service uses. What is collected here reaches further in and has to follow when
the product changes there; each function says what it stands in for, so that
adapting it is one edit in this file.
"""

from __future__ import annotations

from pathlib import Path

from contextgraph.llm import Llm


class _KeepingLlm(Llm):
    """An ``Llm`` that never drops a cached answer.

    The product bounds its cache and removes the oldest answers beyond the bound.
    A measurement is repeatable only as long as every answer it was built on is
    still there, so the evaluation keeps them all.
    """

    def _trim(self, folder: Path) -> None:
        return None


def llm(cache_dir: Path | None = None) -> Llm:
    """The model door of every evaluation command: the product's own, with a cache that only grows."""
    return _KeepingLlm(cache_dir=cache_dir)
