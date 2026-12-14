"""Offline stand-in for a real LLM, used in tests and keyless smoke runs."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from recipe_rag.errors import LLMError
from recipe_rag.llm.base import ChatMessage, LLMResponse

Responder = Callable[[Sequence[ChatMessage]], str]


def echo_responder(messages: Sequence[ChatMessage]) -> str:
    """Reply with the last user message, so it is obvious the answer is not real."""
    last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
    return f"[fake answer] {last_user}"


class FakeLLM:
    """Records every call and answers with ``responder`` (echo by default).

    Pass ``fail_on`` to make calls whose user message contains that substring raise
    ``LLMError`` - handy for testing error handling.
    """

    def __init__(
        self,
        responder: Responder = echo_responder,
        *,
        model: str = "fake-model",
        fail_on: str | None = None,
    ) -> None:
        self._responder = responder
        self._model = model
        self._fail_on = fail_on
        self.calls: list[list[ChatMessage]] = []

    @property
    def model_name(self) -> str:
        return self._model

    def fingerprint(self) -> str:
        return f"fake:{self._model}"

    def complete(self, messages: Sequence[ChatMessage]) -> LLMResponse:
        self.calls.append(list(messages))
        if self._fail_on and any(self._fail_on in m.content for m in messages):
            raise LLMError(f"simulated failure for '{self._fail_on}'")
        return LLMResponse(text=self._responder(messages), model=self._model)
