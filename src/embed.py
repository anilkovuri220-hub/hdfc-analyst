"""
embed.py - turn text into vectors. One place, so indexing and searching always agree.

Two embedders share one interface:
  * FastEmbedEmbedder - a small real model that runs locally for free (default BAAI/bge-small-en-v1.5,
    384 dimensions, about 67 MB, downloaded the first time it is used).
  * HashEmbedder      - a deterministic stand-in ("stub") used by the tests and for offline
    development. It matches on shared words, so it is good enough to test the plumbing,
    but it is NOT a real model: judge search quality only with the real one.

Choose with the EMBED_MODEL environment variable or the --embedder option ("stub" for the stand-in).
Vectors are always unit length, so a dot product is the cosine similarity.
"""

from __future__ import annotations

import hashlib
import os
import re

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
STUB_NAME = "stub"


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """Scale every row to unit length (all-zero rows stay zero)."""
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)


class HashEmbedder:
    """Deterministic bag-of-words embedder for tests: same words, similar vectors."""

    name = STUB_NAME
    dim = 512

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                out[row, int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim] += 1.0
        return normalize_rows(out)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self.embed_documents(texts)


class FastEmbedEmbedder:
    """A real local embedding model through the fastembed library."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        from fastembed import TextEmbedding      # imported here so tests never need the library

        self.name = model_name
        self._model = TextEmbedding(model_name=model_name)
        self.dim = int(len(next(iter(self._model.embed(["dimension probe"])))))

    def embed_documents(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return normalize_rows(np.array(list(self._model.embed(texts, batch_size=batch_size))))

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        # BGE models expect questions to be embedded with their own query instruction.
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return normalize_rows(np.array(list(self._model.query_embed(texts))))


def get_embedder(name: str | None = None):
    """Return the embedder called `name` (default: $EMBED_MODEL, else the BGE small model)."""
    name = name or os.environ.get("EMBED_MODEL", DEFAULT_MODEL)
    return HashEmbedder() if name == STUB_NAME else FastEmbedEmbedder(name)
