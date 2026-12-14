"""Build pipelines by name.

* ``llm_only``   - the LLM alone (baseline);
* ``bm25``       - BM25 retrieval + LLM, falls back to the LLM alone if nothing is found;
* ``embeddings`` - embedding retrieval + LLM, same fallback.

To add a system, write the pipeline class and add one line to ``_FACTORIES``. The CLI, API
and evaluation pick it up automatically.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cached_property
from typing import TYPE_CHECKING

from recipe_rag.config import Settings
from recipe_rag.documents.loaders import load_documents
from recipe_rag.documents.models import Document
from recipe_rag.errors import ConfigError, DataError
from recipe_rag.llm.base import LLMClient
from recipe_rag.llm.factory import build_llm
from recipe_rag.pipelines.base import QAPipeline
from recipe_rag.pipelines.baseline import LLMOnlyPipeline
from recipe_rag.pipelines.rag import RetrievalPipeline
from recipe_rag.retrieval.base import Retriever
from recipe_rag.retrieval.bm25 import BM25Retriever

if TYPE_CHECKING:
    from recipe_rag.retrieval.embeddings import Embedder


class PipelineContext:
    """Shared, lazily created resources. The LLM, documents and indexes are built at most
    once, and only if a pipeline actually needs them (the baseline never loads documents)."""

    def __init__(
        self,
        settings: Settings,
        *,
        llm: LLMClient | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.settings = settings
        self._llm = llm
        self._embedder = embedder

    @cached_property
    def llm(self) -> LLMClient:
        return self._llm if self._llm is not None else build_llm(self.settings)

    @cached_property
    def documents(self) -> list[Document]:
        documents = load_documents(self.settings.documents_dir)
        if not documents:
            raise DataError(f"No documents in {self.settings.documents_dir}")
        return documents

    @cached_property
    def bm25(self) -> BM25Retriever:
        s = self.settings
        return BM25Retriever(self.documents, k1=s.bm25_k1, b=s.bm25_b)

    @cached_property
    def embeddings(self) -> Retriever:
        from recipe_rag.retrieval.embeddings import EmbeddingRetriever, FastEmbedEmbedder

        s = self.settings
        embedder = self._embedder or FastEmbedEmbedder(
            s.embedding_model, cache_dir=s.models_cache_dir
        )
        return EmbeddingRetriever(self.documents, embedder, cache_dir=s.embeddings_cache_dir)

    def rag(self, name: str, retriever: Retriever, min_score: float | None) -> QAPipeline:
        s = self.settings
        return RetrievalPipeline(
            name,
            retriever,
            self.documents,
            self.llm,
            k=s.retrieval_k,
            context_k=s.context_k,
            min_score=min_score,
        )


PipelineFactory = Callable[[PipelineContext], QAPipeline]

_FACTORIES: dict[str, PipelineFactory] = {
    "llm_only": lambda ctx: LLMOnlyPipeline(ctx.llm),
    "bm25": lambda ctx: ctx.rag("bm25", ctx.bm25, ctx.settings.bm25_min_score),
    "embeddings": lambda ctx: ctx.rag(
        "embeddings", ctx.embeddings, ctx.settings.embeddings_min_score
    ),
}

DEFAULT_PIPELINE = "bm25"

AVAILABLE_PIPELINES: tuple[str, ...] = tuple(_FACTORIES)


def build_pipeline(name: str, context: PipelineContext) -> QAPipeline:
    try:
        factory = _FACTORIES[name]
    except KeyError:
        raise ConfigError(
            f"Unknown pipeline '{name}'. Available: {', '.join(AVAILABLE_PIPELINES)}"
        ) from None
    return factory(context)
