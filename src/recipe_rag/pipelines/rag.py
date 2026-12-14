"""Retrieval-augmented generation with a fallback to the LLM's own knowledge.

For each question:

1. The retriever (BM25 or embeddings) returns the top ``k`` recipes. All of them are kept in
   ``Answer.retrieved`` - that is what hit rate@k is measured on.
2. Recipes scoring at least ``min_score`` are candidates for the prompt; the best
   ``context_k`` of them go to the LLM. If none passes the threshold, retrieval found nothing
   relevant and the question goes to the LLM alone (the baseline prompt): ``source=llm``.
3. With recipes in the prompt, the LLM itself decides: it answers from them and starts with
   ``[DOCS: <id>]``, or answers from its own knowledge and starts with ``[LLM]``. The tag is
   removed from the answer text and stored in ``Answer.source`` / ``Answer.cited_doc``.

So the threshold catches the obvious "nothing found" cases cheaply, and the model handles
the rest (it understands that a borscht recipe does not answer "how many grams in a kg").
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from typing import Any

from recipe_rag.documents.models import Document
from recipe_rag.llm.base import ChatMessage, LLMClient
from recipe_rag.pipelines.base import Answer, AnswerSource
from recipe_rag.pipelines.baseline import LLMOnlyPipeline
from recipe_rag.prompts import (
    BASELINE_PROMPT_VERSION,
    RAG_DOC_SEPARATOR,
    RAG_DOC_TEMPLATE,
    RAG_PROMPT_VERSION,
    RAG_SYSTEM_PROMPT,
    RAG_USER_TEMPLATE,
)
from recipe_rag.retrieval.base import RetrievedDoc, Retriever

# "[DOCS: r00123]", "[DOCS]", "[LLM]" - also wrapped in ** or ` by chatty models.
_TAG_RE = re.compile(r"[*`_]*\[\s*(DOCS|LLM)\s*(?::\s*([^\]]*))?\]\s*[*`_]*\s*:?\s*", re.I)


def parse_source_tag(
    text: str, allowed_doc_ids: Sequence[str] = ()
) -> tuple[str, AnswerSource, str | None]:
    """Split the model reply into (clean answer, source, cited doc id)."""
    match = _TAG_RE.search(text)
    if match is None:
        return text.strip(), "unknown", None
    clean = (text[: match.start()] + text[match.end() :]).strip()
    if match.group(1).upper() == "LLM":
        return clean, "llm", None
    cited = None
    for candidate in re.split(r"[,\s]+", (match.group(2) or "").strip()):
        candidate = candidate.strip("[]'\"")
        if candidate in allowed_doc_ids:
            cited = candidate
            break
    return clean, "docs", cited


class RetrievalPipeline:
    def __init__(
        self,
        name: str,
        retriever: Retriever,
        documents: Sequence[Document],
        llm: LLMClient,
        *,
        k: int = 5,
        context_k: int = 3,
        min_score: float | None = None,
        max_doc_chars: int = 6000,
    ) -> None:
        if k <= 0 or context_k <= 0:
            raise ValueError("k and context_k must be positive")
        self.name = name
        self._retriever = retriever
        self._documents = {doc.doc_id: doc for doc in documents}
        self._llm = llm
        self._k = k
        self._context_k = min(context_k, k)
        self._min_score = min_score
        self._max_doc_chars = max_doc_chars
        self._fallback = LLMOnlyPipeline(llm)

    def select_context(self, retrieved: Sequence[RetrievedDoc]) -> list[RetrievedDoc]:
        passing = [
            hit for hit in retrieved if self._min_score is None or hit.score >= self._min_score
        ]
        return passing[: self._context_k]

    def build_messages(self, question: str, context: Sequence[RetrievedDoc]) -> list[ChatMessage]:
        blocks = []
        for hit in context:
            text = self._documents[hit.doc_id].text[: self._max_doc_chars]
            blocks.append(RAG_DOC_TEMPLATE.format(doc_id=hit.doc_id, text=text))
        user = RAG_USER_TEMPLATE.format(context=RAG_DOC_SEPARATOR.join(blocks), question=question)
        return [
            ChatMessage(role="system", content=RAG_SYSTEM_PROMPT),
            ChatMessage(role="user", content=user),
        ]

    def answer(self, question: str) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty")
        start = time.perf_counter()
        retrieved = self._retriever.retrieve(question, self._k)
        context = self.select_context(retrieved)

        if context:
            response = self._llm.complete(self.build_messages(question, context))
            text, source, cited = parse_source_tag(response.text, [hit.doc_id for hit in context])
        else:  # nothing relevant found: plain LLM
            response = self._llm.complete(self._fallback.build_messages(question))
            text, source, cited = response.text, "llm", None

        return Answer(
            question=question,
            answer=text,
            pipeline=self.name,
            model=response.model,
            source=source,
            cited_doc=cited,
            retrieved=list(retrieved),
            latency_s=round(time.perf_counter() - start, 3),
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            cached=response.cached,
        )

    def describe(self) -> dict[str, Any]:
        describe_retriever = getattr(self._retriever, "describe", None)
        return {
            "pipeline": self.name,
            "model": self._llm.model_name,
            "llm": self._llm.fingerprint(),
            "prompt_version": RAG_PROMPT_VERSION,
            "fallback_prompt_version": BASELINE_PROMPT_VERSION,
            "k": self._k,
            "context_k": self._context_k,
            "min_score": self._min_score,
            "n_documents": len(self._documents),
            **(describe_retriever() if callable(describe_retriever) else {}),
        }
