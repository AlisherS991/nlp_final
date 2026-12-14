"""Baseline: the LLM answers from its own knowledge, with no retrieved documents."""

from __future__ import annotations

import time
from typing import Any

from recipe_rag.llm.base import ChatMessage, LLMClient
from recipe_rag.pipelines.base import Answer
from recipe_rag.prompts import (
    BASELINE_PROMPT_VERSION,
    BASELINE_SYSTEM_PROMPT,
    BASELINE_USER_TEMPLATE,
)


class LLMOnlyPipeline:
    name = "llm_only"

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def build_messages(self, question: str) -> list[ChatMessage]:
        return [
            ChatMessage(role="system", content=BASELINE_SYSTEM_PROMPT),
            ChatMessage(role="user", content=BASELINE_USER_TEMPLATE.format(question=question)),
        ]

    def answer(self, question: str) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty")
        start = time.perf_counter()
        response = self._llm.complete(self.build_messages(question))
        return Answer(
            question=question,
            answer=response.text,
            pipeline=self.name,
            model=response.model,
            retrieved=[],
            latency_s=round(time.perf_counter() - start, 3),
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            cached=response.cached,
        )

    def describe(self) -> dict[str, Any]:
        return {
            "pipeline": self.name,
            "model": self._llm.model_name,
            "llm": self._llm.fingerprint(),
            "prompt_version": BASELINE_PROMPT_VERSION,
        }
