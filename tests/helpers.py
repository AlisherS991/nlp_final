"""Test helpers shared by several test modules (pytest puts tests/ on sys.path)."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np

from recipe_rag.text import tokenize


class HashEmbedder:
    """Bag-of-stems hashed into 256 dims: texts sharing words get similar vectors."""

    name = "test/hash-embedder"

    def __init__(self) -> None:
        self.document_calls = 0

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(256, dtype=np.float32)
        for token in tokenize(text):
            vec[int(hashlib.md5(token.encode()).hexdigest(), 16) % 256] += 1.0
        return vec

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.document_calls += 1
        return np.stack([self._vector(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)
