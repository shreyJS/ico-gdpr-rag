"""Turn text into vectors ("embeddings") with Vertex AI.

An embedding is a list of numbers that places a text in a space where similar *meanings* sit
close together. We embed every chunk once (ingest) and every question at query time, then find
the nearest chunks.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def _normalise(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


def _with_retry(fn, attempts: int = 5):
    """Retry transient errors (429 rate limit / 5xx) with exponential backoff."""
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - SDK raises several error types
            code = getattr(exc, "code", None)
            transient = code in (429, 500, 502, 503, 504)
            if not transient or i == attempts - 1:
                raise
            time.sleep(2**i)


class VertexEmbedder:
    def __init__(self, *, project: str, location: str, model: str, dims: int):
        from google import genai  # imported lazily so tests don't need credentials

        self._client = genai.Client(vertexai=True, project=project, location=location)
        self._model = model
        self._dims = dims

    def _embed(self, text: str, task: str) -> np.ndarray:
        from google.genai import types

        cfg = types.EmbedContentConfig(task_type=task, output_dimensionality=self._dims)
        resp = _with_retry(
            lambda: self._client.models.embed_content(model=self._model, contents=text, config=cfg)
        )
        # Truncated (reduced-dimension) vectors are not unit length, so we normalise ourselves.
        return _normalise(np.array(resp.embeddings[0].values, dtype=np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        # This model accepts one text per request, so we parallelise a few at a time.
        with ThreadPoolExecutor(max_workers=4) as pool:
            vecs = list(pool.map(lambda t: self._embed(t, "RETRIEVAL_DOCUMENT"), texts))
        return np.vstack(vecs)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed(text, "RETRIEVAL_QUERY")
