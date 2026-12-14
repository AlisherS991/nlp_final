"""Client for any OpenAI-compatible chat-completions API.

Most free-tier and local options speak this protocol, so one client covers them; only
``base_url`` / ``model`` / ``api_key`` change. Examples (check the provider's docs for
current model names):

* OpenAI:  base_url unset
* Groq:    https://api.groq.com/openai/v1
* Gemini:  https://generativelanguage.googleapis.com/v1beta/openai/
* Ollama:  http://localhost:11434/v1   (no key needed)
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import httpx
import openai

from recipe_rag.errors import LLMError
from recipe_rag.llm.base import ChatMessage, LLMResponse


class OpenAICompatibleClient:
    def __init__(
        self,
        *,
        model: str,
        api_key: str | None,
        base_url: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        reasoning_effort: str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._model = model
        self._base_url = base_url
        self._temperature = temperature
        self._max_tokens = max_tokens
        # For reasoning models (gpt-oss on Groq: low / medium / high). None = not sent.
        self._reasoning_effort = reasoning_effort
        # The SDK retries 408/409/429/5xx and connection errors with exponential backoff.
        self._client = openai.OpenAI(
            api_key=api_key or "not-needed",
            base_url=base_url,
            timeout=timeout_s,
            max_retries=max_retries,
            http_client=http_client,
        )

    @property
    def model_name(self) -> str:
        return self._model

    def fingerprint(self) -> str:
        params: dict[str, object] = {
            "provider": "openai_compatible",
            "base_url": self._base_url,
            "model": self._model,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }
        if self._reasoning_effort is not None:  # only when set: old cache keys stay valid
            params["reasoning_effort"] = self._reasoning_effort
        return json.dumps(params, sort_keys=True)

    def complete(self, messages: Sequence[ChatMessage]) -> LLMResponse:
        extra: dict[str, object] = {}
        if self._reasoning_effort is not None:
            extra["reasoning_effort"] = self._reasoning_effort
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[m.model_dump() for m in messages],
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                **extra,  # type: ignore[arg-type]
            )
        except openai.APIError as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc

        if not response.choices:
            raise LLMError("LLM returned no choices")
        choice = response.choices[0]
        text = choice.message.content
        usage = response.usage
        if not (text or "").strip():
            # Typical for reasoning models (gpt-oss): the whole token budget went into
            # thinking and no answer was written. Fail loudly instead of returning "".
            if choice.finish_reason == "length":
                used = usage.completion_tokens if usage else self._max_tokens
                raise LLMError(
                    f"The model used all {used} tokens on reasoning and wrote no answer. "
                    "Raise RAG_LLM_MAX_TOKENS or set RAG_LLM_REASONING_EFFORT=low."
                )
            raise LLMError(f"LLM returned an empty message (finish_reason={choice.finish_reason})")
        return LLMResponse(
            text=text.strip(),
            model=response.model or self._model,
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
        )
