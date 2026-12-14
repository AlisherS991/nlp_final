"""Dense retrieval: recipes and questions become vectors, and the nearest recipes win.

A neural model (default ``BAAI/bge-small-en-v1.5``, 384 dimensions, ~70 MB, runs on CPU via
ONNX - no PyTorch, no GPU) maps text to a vector so that texts with similar *meaning* end up
close together. Closeness is cosine similarity: the vectors are L2-normalised, so it is just
a dot product, between -1 and 1.

Embedding 5000 recipes takes a few minutes on a laptop CPU, so the document matrix is saved
to ``.cache/embeddings/`` and reused while the model and the documents stay the same.

The model is behind the small ``Embedder`` interface; tests use a fake embedder, so they
need neither the model download nor ``fastembed``.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from recipe_rag.documents.models import Document
from recipe_rag.errors import ConfigError
from recipe_rag.retrieval.base import RetrievedDoc

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
_PROGRESS_CHUNK = 500  # documents per progress line while embedding the collection
# BGE v1.5 retrieves better when short queries carry this instruction (documents do not).
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    @property
    def name(self) -> str: ...

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Shape (len(texts), dim)."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Shape (dim,)."""
        ...


class FastEmbedEmbedder:
    """``fastembed`` (ONNX Runtime) model. The model is downloaded once into ``cache_dir``."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        cache_dir: Path | None = None,
        query_prefix: str | None = None,
        batch_size: int = 64,
    ) -> None:
        # Harmless Hugging Face notices that look like errors on Windows: "no symlinks" (the
        # cache still works) and "unauthenticated requests" (no token needed for this model).
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise ConfigError(
                'The embeddings pipeline needs fastembed: pip install -e ".[embeddings]"'
            ) from exc
        if query_prefix is None:
            query_prefix = BGE_QUERY_PREFIX if "bge-" in model_name.lower() else ""
        self._name = model_name
        self._query_prefix = query_prefix
        self._batch_size = batch_size
        logger.info("Loading embedding model %s (first run downloads it)", model_name)
        self._model = TextEmbedding(
            model_name=model_name, cache_dir=str(cache_dir) if cache_dir else None
        )

    @property
    def name(self) -> str:
        return self._name

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._model.passage_embed(list(texts), batch_size=self._batch_size)
        return np.asarray(list(vectors), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        [vector] = list(self._model.query_embed([self._query_prefix + text]))
        return np.asarray(vector, dtype=np.float32)


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def corpus_fingerprint(model_name: str, documents: Sequence[Document]) -> str:
    digest = hashlib.sha256(model_name.encode("utf-8"))
    for doc in documents:
        digest.update(b"\0" + doc.doc_id.encode("utf-8") + b"\0" + doc.text.encode("utf-8"))
    return digest.hexdigest()[:16]


class EmbeddingRetriever:
    name = "embeddings"

    def __init__(
        self,
        documents: Sequence[Document],
        embedder: Embedder,
        *,
        cache_dir: Path | None = None,
        progress: bool = True,
    ) -> None:
        if not documents:
            raise ValueError("Need at least one document")
        self._doc_ids = [doc.doc_id for doc in documents]
        self._embedder = embedder
        self._matrix = self._load_or_embed(documents, cache_dir, progress)

    def _load_or_embed(
        self, documents: Sequence[Document], cache_dir: Path | None, progress: bool
    ) -> np.ndarray:
        cache_file = None
        if cache_dir is not None:
            slug = re.sub(r"[^A-Za-z0-9]+", "-", self._embedder.name).strip("-")
            fingerprint = corpus_fingerprint(self._embedder.name, documents)
            cache_file = cache_dir / f"{slug}_{fingerprint}.npy"
            if cache_file.is_file():
                matrix = np.load(cache_file)
                if matrix.shape[0] == len(documents):
                    logger.info("Loaded document embeddings from %s", cache_file)
                    return matrix

        texts = [doc.text for doc in documents]
        show = progress and len(texts) > 200
        if show:
            # One-time long step: WARNING level so the CLI shows it without --verbose.
            logger.warning(
                "Embedding %d documents with %s - one time only, the result is cached "
                "(a few minutes on CPU)...",
                len(texts),
                self._embedder.name,
            )
        start = time.perf_counter()
        parts = []
        for begin in range(0, len(texts), _PROGRESS_CHUNK):
            parts.append(self._embedder.embed_documents(texts[begin : begin + _PROGRESS_CHUNK]))
            done = min(begin + _PROGRESS_CHUNK, len(texts))
            if show:
                logger.warning(
                    "  embedded %d / %d (%.0f s)", done, len(texts), time.perf_counter() - start
                )
        matrix = _normalize(np.concatenate(parts)).astype(np.float32)
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_file, matrix)
        return matrix

    @property
    def dim(self) -> int:
        return int(self._matrix.shape[1])

    def retrieve(self, query: str, k: int) -> list[RetrievedDoc]:
        if k <= 0:
            raise ValueError("k must be positive")
        q = _normalize(self._embedder.embed_query(query).astype(np.float32))
        scores = self._matrix @ q
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.lexsort((top, -scores[top]))]  # by score, ties by position
        return [
            RetrievedDoc(doc_id=self._doc_ids[i], score=round(float(scores[i]), 4)) for i in top
        ]

    def describe(self) -> dict[str, object]:
        return {"retriever": self.name, "embedding_model": self._embedder.name}
