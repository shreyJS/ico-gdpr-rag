"""A tiny in-process vector store (exact cosine search with numpy).

For a few hundred chunks, brute-force search is fast and has no moving parts. The interface is
deliberately small so it can be swapped for Firestore / pgvector / Vertex Vector Search later.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunking import Chunk


class IndexMismatchError(RuntimeError):
    pass


class InMemoryStore:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, meta: dict):
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        self.chunks = chunks
        self.vectors = vectors.astype(np.float32)
        self.meta = meta

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        """Return the top-k (chunk, cosine score). Vectors are pre-normalised, so dot == cosine."""
        if len(self.chunks) == 0:
            return []
        scores = self.vectors @ query_vec.astype(np.float32)
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "vectors.npz", vectors=self.vectors)
        (d / "chunks.json").write_text(
            json.dumps([asdict(c) for c in self.chunks], ensure_ascii=False), encoding="utf-8"
        )
        (d / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path, *, expect_model: str, expect_dims: int) -> InMemoryStore:
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        # Query and document vectors MUST come from the same model and dimensionality.
        if meta.get("embed_model") != expect_model or meta.get("dims") != expect_dims:
            raise IndexMismatchError(
                f"Index built with {meta.get('embed_model')}/{meta.get('dims')} "
                f"but app configured for {expect_model}/{expect_dims}. Re-run ingest."
            )
        vectors = np.load(d / "vectors.npz")["vectors"]
        raw = json.loads((d / "chunks.json").read_text(encoding="utf-8"))
        return cls([Chunk(**c) for c in raw], vectors, meta)
