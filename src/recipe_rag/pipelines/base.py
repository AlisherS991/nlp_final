"""The question-answering pipeline interface.

All three systems compared in the project - LLM alone, BM25 + LLM, embeddings + LLM -
implement ``QAPipeline``. The evaluation runner, the CLI and the API work only with this
interface, so every system is measured by the same code on the same questions.
"""

from __future__ import annotations

from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from recipe_rag.retrieval.base import RetrievedDoc

# Where the answer came from:
#   docs    - from our recipes (the LLM was given retrieved recipes and used them)
#   llm     - from the LLM's own knowledge (baseline, or RAG fell back)
#   unknown - recipes were given but the model did not say whether it used them
AnswerSource = Literal["docs", "llm", "unknown"]


class Answer(BaseModel):
    question: str
    answer: str
    pipeline: str
    model: str
    source: AnswerSource = "llm"
    cited_doc: str | None = None
    retrieved: list[RetrievedDoc] = Field(default_factory=list)
    latency_s: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached: bool = False

    @property
    def retrieved_doc_ids(self) -> list[str]:
        return [doc.doc_id for doc in self.retrieved]


class QAPipeline(Protocol):
    name: str

    def answer(self, question: str) -> Answer: ...

    def describe(self) -> dict[str, Any]:
        """Configuration saved with each evaluation run (model, prompt version, k, ...)."""
        ...
