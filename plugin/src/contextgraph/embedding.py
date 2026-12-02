"""Local text embeddings. No network after the model has been downloaded once.

Two embedders share one interface:

``FastEmbedder``  the real multilingual model, run locally through ONNX.
``HashEmbedder``  a deterministic stand-in (one hash-seeded random vector per word),
                  used by the offline tests and selectable with ``CG_EMBEDDER=hash``.

Every vector is float32 and has unit length, so cosine similarity is a plain
dot product everywhere else in the code.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
import warnings
from collections import OrderedDict
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from . import paths
from .constants import EMBEDDING_DIM, EMBEDDING_MODEL
from .errors import ContextGraphError
from .text import STOPWORDS

_CACHE_SIZE = 512
_WORD = re.compile(r"\w+", re.UNICODE)


class EmbeddingUnavailable(ContextGraphError):
    """The model cannot be loaded (first start without network, broken cache ...)."""


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """One unit vector per text, shape ``(len(texts), dim)``."""

    def embed_one(self, text: str) -> np.ndarray: ...

    def load(self) -> None:
        """Make the model usable now. On the very first start this downloads it."""


class _Cached:
    """Shared single-text cache: a prompt is embedded once for statements and documents."""

    def __init__(self) -> None:
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_lock = threading.Lock()

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError

    def load(self) -> None:
        """Nothing to load by default."""

    def embed_one(self, text: str) -> np.ndarray:
        with self._cache_lock:
            cached = self._cache.get(text)
            if cached is not None:
                self._cache.move_to_end(text)
                return cached
        vector = self.embed([text])[0]
        with self._cache_lock:
            self._cache[text] = vector
            while len(self._cache) > _CACHE_SIZE:
                self._cache.popitem(last=False)
        return vector


def _unit(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    return matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9)


class HashEmbedder(_Cached):
    """Texts that share content words are similar; nothing else is. Fast, offline, reproducible."""

    name = "hash-384"
    dim = EMBEDDING_DIM

    def __init__(self) -> None:
        super().__init__()
        self._words: dict[str, np.ndarray] = {}

    def _word(self, word: str) -> np.ndarray:
        vector = self._words.get(word)
        if vector is None:
            seed = int.from_bytes(hashlib.sha256(word.encode("utf-8")).digest()[:8], "little")
            vector = np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)
            self._words[word] = vector
        return vector

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            words = _WORD.findall((text or "").lower())
            # Function words carry no meaning; a real model ignores them too.
            for word in [w for w in words if w not in STOPWORDS] or words or ["<empty>"]:
                out[row] += self._word(word)
        return _unit(out)


class FastEmbedder(_Cached):
    """``paraphrase-multilingual-MiniLM-L12-v2`` through fastembed.

    With ``on_demand`` the model is loaded by whoever needs it first. A service
    turns that off and loads in the background instead: a prompt must never wait
    for a download, so until the model is there ``embed`` raises
    ``EmbeddingUnavailable`` and reading falls back to full text.
    """

    dim = EMBEDDING_DIM

    def __init__(self, model: str = EMBEDDING_MODEL, *, on_demand: bool = True) -> None:
        super().__init__()
        self.name = model
        self.on_demand = on_demand
        self._model = None
        self._load_lock = threading.Lock()
        self._failure: str | None = None

    def load(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            try:
                from fastembed import TextEmbedding

                cache = paths.model_cache_dir()
                cache.mkdir(parents=True, exist_ok=True)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self._model = TextEmbedding(self.name, cache_dir=str(cache))
                self._failure = None
            except Exception as error:
                self._failure = f"{type(error).__name__}: {error}"
                raise EmbeddingUnavailable(self._failure) from error

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self._model is None:
            if not self.on_demand:
                raise EmbeddingUnavailable(self._failure or "the model is still loading")
            self.load()
        return _unit(np.array(list(self._model.embed(list(texts), batch_size=64))))

    @property
    def failure(self) -> str | None:
        return self._failure


def get_embedder(*, on_demand: bool = True) -> Embedder:
    """The embedder selected by ``CG_EMBEDDER`` (``hash`` or a fastembed model name)."""
    choice = os.environ.get("CG_EMBEDDER", "").strip()
    if choice == "hash":
        return HashEmbedder()
    return FastEmbedder(choice or EMBEDDING_MODEL, on_demand=on_demand)


def section_text(title: str, heading: str, text: str) -> str:
    """What is embedded for a document section."""
    head = " › ".join(part for part in (title, heading) if part)
    return f"{head}: {text[:700]}" if head else text[:700]
