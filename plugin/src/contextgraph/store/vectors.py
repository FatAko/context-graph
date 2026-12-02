"""An exact, in-memory vector index.

Vectors are persisted next to their rows in SQLite, so the database stays the
single source of truth; this index is a rebuildable view of the *active* rows.
Exact search keeps results deterministic and makes restricting a search to a
candidate set trivial. At v1 scale (tens of thousands of vectors) a full scan
takes well under a millisecond.
"""

from __future__ import annotations

from collections.abc import Collection

import numpy as np

STORAGE_DTYPE = np.float16
_TIE = 1e-6
#: Room for this many vectors to begin with; the index doubles whenever it is full.
_FIRST_CAPACITY = 1024


def to_blob(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype=STORAGE_DTYPE).tobytes()


def from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=STORAGE_DTYPE).astype(np.float32)


def as_stored(vector: np.ndarray) -> np.ndarray:
    """A vector as coarse as it is kept on disk: what an index holds must be what a restart would load."""
    return from_blob(to_blob(vector))


class VectorIndex:
    """Unit vectors keyed by integer id, each tagged with an integer group (its node).

    Which model the vectors come from is none of the index's business, so it takes
    its dimension from the first vector it is given. From then on every vector has
    to have that dimension: two models side by side would compare nothing.
    """

    def __init__(self) -> None:
        self.dim: int | None = None
        self._matrix = np.zeros((_FIRST_CAPACITY, 0), dtype=np.float32)
        self._ids = np.zeros(_FIRST_CAPACITY, dtype=np.int64)
        self._groups = np.zeros(_FIRST_CAPACITY, dtype=np.int64)
        self._row: dict[int, int] = {}
        self._size = 0

    def add(self, key: int, vector: np.ndarray, group: int = 0) -> None:
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        if self.dim is None:
            self.dim = vector.shape[0]
            self._matrix = np.zeros((self._matrix.shape[0], self.dim), dtype=np.float32)
        elif vector.shape[0] != self.dim:
            raise ValueError(f"expected a vector of {self.dim} dimensions, got {vector.shape[0]}")
        row = self._row.get(key)
        if row is None:
            if self._size == self._matrix.shape[0]:
                self._grow()
            row = self._size
            self._size += 1
            self._row[key] = row
            self._ids[row] = key
        self._matrix[row] = vector
        self._groups[row] = group

    def remove(self, key: int) -> None:
        row = self._row.pop(key, None)
        if row is None:
            return
        last = self._size - 1
        if row != last:
            self._matrix[row] = self._matrix[last]
            self._ids[row] = self._ids[last]
            self._groups[row] = self._groups[last]
            self._row[int(self._ids[row])] = row
        self._size = last

    def regroup(self, old: int, new: int) -> None:
        """Whatever was tagged with one group belongs to another from now on."""
        groups = self._groups[: self._size]
        groups[groups == old] = new

    def search(self, query: np.ndarray, limit: int, groups: Collection[int] | None = None) -> list[tuple[int, float]]:
        """The ``limit`` most similar keys, best first; ``groups`` restricts the candidates."""
        if self._size == 0 or limit <= 0:
            return []
        query = np.asarray(query, dtype=np.float32).reshape(-1)
        if groups is None:
            rows = None
            scores = self._matrix[: self._size] @ query
        else:
            wanted = np.fromiter(groups, dtype=np.int64, count=len(groups))
            rows = np.flatnonzero(np.isin(self._groups[: self._size], wanted))
            if rows.size == 0:
                return []
            scores = self._matrix[rows] @ query
        total = scores.shape[0]
        count = min(limit, total)
        if count < total:
            # Keep everything that ties with the last place, then order deterministically.
            threshold = np.partition(scores, total - count)[total - count] - _TIE
            top = np.flatnonzero(scores >= threshold)
        else:
            top = np.arange(total)
        keys = self._ids[top] if rows is None else self._ids[rows[top]]
        # Equal vectors can differ in the last float bit; ties are broken by key so
        # that results never depend on insertion order or memory layout.
        order = np.lexsort((keys, -np.round(scores[top], 6)))[:count]
        return [(int(keys[i]), float(scores[top][i])) for i in order]

    def scores(self, query: np.ndarray, keys: Collection[int]) -> dict[int, float]:
        """Similarity of the query to specific keys; unknown keys are left out."""
        rows = [(key, self._row[key]) for key in keys if key in self._row]
        if not rows:
            return {}
        query = np.asarray(query, dtype=np.float32).reshape(-1)
        values = self._matrix[[row for _, row in rows]] @ query
        return {key: float(value) for (key, _), value in zip(rows, values, strict=True)}

    def _grow(self) -> None:
        capacity = self._matrix.shape[0] * 2
        for name in ("_matrix", "_ids", "_groups"):
            old = getattr(self, name)
            new = np.zeros((capacity, *old.shape[1:]), dtype=old.dtype)
            new[: self._size] = old[: self._size]
            setattr(self, name, new)
