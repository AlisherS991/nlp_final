from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class Document(BaseModel):
    """One recipe (one retrievable unit).

    ``doc_id`` is what test questions point to in their ``source_doc`` column, and what
    retrieval hit rate is measured against. ``text`` is the full text that gets indexed and
    shown to the LLM (it already includes the title).
    """

    model_config = ConfigDict(frozen=True)

    doc_id: str = Field(min_length=1)
    title: str
    text: str = Field(min_length=1)
    source: str
    metadata: dict[str, str] = Field(default_factory=dict)
