"""The LLM interface every pipeline depends on.

Pipelines only see ``LLMClient``; they never import ``openai`` directly. That keeps them
testable with ``FakeLLM`` and lets you switch provider (Groq, Gemini, Ollama, ...) through
settings alone, without touching pipeline code.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class LLMResponse(BaseModel):
    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached: bool = False


@runtime_checkable
class LLMClient(Protocol):
    @property
    def model_name(self) -> str: ...

    def fingerprint(self) -> str:
        """Everything that changes the output for the same messages (model, temperature, ...).

        Used as part of the cache key, so changing e.g. temperature never returns stale
        cached answers.
        """
        ...

    def complete(self, messages: Sequence[ChatMessage]) -> LLMResponse:
        """Return the model's reply. Raise ``recipe_rag.errors.LLMError`` on failure."""
        ...
