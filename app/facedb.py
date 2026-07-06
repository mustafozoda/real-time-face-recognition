"""Persistent store of named face embeddings + cosine-similarity matching.

One row per enrolled photo/sample (not one averaged row per person):
matching against every sample and taking the best hit is more robust to
pose/lighting variation than comparing to a single mean embedding.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

EMBEDDING_DIM = 512


class FaceDB:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._names: list[str] = []
        self._sources: list[str] = []
        self._matrix = np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            data = np.load(self._path, allow_pickle=False)
            names = [str(n) for n in data["names"]]
            sources = [str(s) for s in data["sources"]]
            matrix = np.asarray(data["embeddings"], dtype=np.float32)
        except Exception:
            return  # corrupt/old file: start empty, a rescan rebuilds it
        if matrix.ndim == 2 and matrix.shape[1] == EMBEDDING_DIM and matrix.shape[0] == len(names) == len(sources):
            self._names, self._sources, self._matrix = names, sources, matrix

    def save(self) -> None:
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                self._path,
                names=np.array(self._names, dtype=np.str_),
                sources=np.array(self._sources, dtype=np.str_),
                embeddings=self._matrix,
            )

    def add(self, name: str, embedding: np.ndarray, source: str) -> None:
        emb = np.asarray(embedding, dtype=np.float32).reshape(1, EMBEDDING_DIM)
        with self._lock:
            self._names.append(name)
            self._sources.append(source)
            self._matrix = np.vstack([self._matrix, emb])

    def rebuild(self, entries) -> None:
        """Replace the whole DB. `entries` is an iterable of (name, embedding, source)."""
        names: list[str] = []
        sources: list[str] = []
        rows: list[np.ndarray] = []
        for name, emb, source in entries:
            names.append(name)
            sources.append(source)
            rows.append(np.asarray(emb, dtype=np.float32).reshape(EMBEDDING_DIM))
        with self._lock:
            self._names = names
            self._sources = sources
            self._matrix = np.vstack(rows) if rows else np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

    def remove_person(self, name: str) -> int:
        with self._lock:
            keep = [i for i, n in enumerate(self._names) if n != name]
            removed = len(self._names) - len(keep)
            if removed:
                self._names = [self._names[i] for i in keep]
                self._sources = [self._sources[i] for i in keep]
                self._matrix = (
                    self._matrix[keep] if keep else np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
                )
            return removed

    def match(self, embedding: np.ndarray) -> tuple[str | None, float]:
        """Best cosine similarity over all stored samples (embeddings are L2-normalized,
        so the dot product is the cosine similarity)."""
        with self._lock:
            if self._matrix.shape[0] == 0:
                return None, 0.0
            sims = self._matrix @ np.asarray(embedding, dtype=np.float32)
            idx = int(np.argmax(sims))
            return self._names[idx], float(sims[idx])

    def people(self) -> dict[str, int]:
        """Enrolled person -> number of samples."""
        with self._lock:
            counts: dict[str, int] = {}
            for n in self._names:
                counts[n] = counts.get(n, 0) + 1
            return counts

    def __len__(self) -> int:
        with self._lock:
            return self._matrix.shape[0]
