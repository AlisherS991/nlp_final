"""Retriever interface.

Not used by the baseline (the LLM-only pipeline retrieves nothing), but defined now so the
next steps - BM25 and embedding retrievers - plug into the same ``Answer`` / evaluation code
without changes: each retriever just implements ``retrieve``.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel


class RetrievedDoc(BaseModel):
    doc_id: str
    score: float


class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, k: int) -> list[RetrievedDoc]:
        """Return up to ``k`` documents, best first."""
        ...
