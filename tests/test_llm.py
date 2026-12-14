from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from recipe_rag.config import Settings
from recipe_rag.errors import ConfigError, LLMError
from recipe_rag.llm.base import ChatMessage, LLMClient
from recipe_rag.llm.cache import CachedLLM
from recipe_rag.llm.factory import build_llm
from recipe_rag.llm.fake import FakeLLM
from recipe_rag.llm.openai_compat import OpenAICompatibleClient

MESSAGES = [ChatMessage(role="user", content="Сколько варить борщ?")]


# --- cache ----------------------------------------------------------------------------


def test_cache_returns_stored_answer_without_calling_model(tmp_path: Path) -> None:
    inner = FakeLLM()
    cached = CachedLLM(inner, tmp_path / "c.sqlite")
    first = cached.complete(MESSAGES)
    second = cached.complete(MESSAGES)
    assert len(inner.calls) == 1
    assert (first.cached, second.cached) == (False, True)
    assert first.text == second.text


def test_cache_persists_across_instances(tmp_path: Path) -> None:
    CachedLLM(FakeLLM(), tmp_path / "c.sqlite").complete(MESSAGES)
    inner = FakeLLM()
    assert CachedLLM(inner, tmp_path / "c.sqlite").complete(MESSAGES).cached
    assert inner.calls == []


def test_cache_key_depends_on_messages_and_model(tmp_path: Path) -> None:
    path = tmp_path / "c.sqlite"
    inner = FakeLLM()
    cached = CachedLLM(inner, path)
    cached.complete(MESSAGES)
    cached.complete([ChatMessage(role="user", content="Другой вопрос")])
    assert len(inner.calls) == 2

    other_model = FakeLLM(model="other")
    CachedLLM(other_model, path).complete(MESSAGES)
    assert len(other_model.calls) == 1


def test_errors_are_not_cached(tmp_path: Path) -> None:
    failing = CachedLLM(FakeLLM(fail_on="борщ"), tmp_path / "c.sqlite")
    with pytest.raises(LLMError):
        failing.complete(MESSAGES)
    working = FakeLLM()
    CachedLLM(working, tmp_path / "c.sqlite").complete(MESSAGES)
    assert len(working.calls) == 1


# --- OpenAI-compatible client (HTTP mocked, no network) -------------------------------


def make_client(handler) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        model="test-model",
        api_key="sk-test",
        base_url="https://llm.example/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_openai_client_sends_request_and_parses_response() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "  1,5 часа  "},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
            },
        )

    response = make_client(handler).complete(MESSAGES)
    assert response.text == "1,5 часа"
    assert (response.prompt_tokens, response.completion_tokens) == (12, 3)
    assert seen["url"] == "https://llm.example/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-test"
    assert seen["body"]["model"] == "test-model"
    assert seen["body"]["temperature"] == 0.0
    assert seen["body"]["messages"] == [{"role": "user", "content": "Сколько варить борщ?"}]


@pytest.mark.parametrize("status", [401, 429, 500])
def test_openai_client_wraps_http_errors(status: int) -> None:
    client = make_client(lambda request: httpx.Response(status, json={"error": {"message": "x"}}))
    with pytest.raises(LLMError):
        client.complete(MESSAGES)


# --- factory --------------------------------------------------------------------------


def test_factory_requires_model_name(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, llm_api_key=SecretStr("k"), cache_enabled=False)
    with pytest.raises(ConfigError, match="RAG_LLM_MODEL"):
        build_llm(settings)


def test_factory_requires_key_unless_local_server() -> None:
    with pytest.raises(ConfigError, match="RAG_LLM_API_KEY"):
        build_llm(Settings(_env_file=None, llm_model="m", cache_enabled=False))
    local = build_llm(
        Settings(
            _env_file=None,
            llm_model="m",
            llm_base_url="http://localhost:11434/v1",
            cache_enabled=False,
        )
    )
    assert isinstance(local, OpenAICompatibleClient)


def test_factory_wraps_in_cache(tmp_path: Path) -> None:
    llm = build_llm(Settings(_env_file=None, llm_provider="fake", cache_path=tmp_path / "c.sqlite"))
    assert isinstance(llm, CachedLLM)
    assert isinstance(llm, LLMClient)


def test_settings_read_env_with_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_LLM_MODEL", "from-env")
    monkeypatch.setenv("RAG_LLM_API_KEY", "secret")
    settings = Settings(_env_file=None)
    assert settings.llm_model == "from-env"
    assert "secret" not in repr(settings)  # SecretStr hides the key in logs


def _completion(content: str | None, finish_reason: str, completion_tokens: int) -> dict:
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": completion_tokens,
            "total_tokens": 10 + completion_tokens,
        },
    }


def test_reasoning_ran_out_of_tokens_is_a_clear_error() -> None:
    client = make_client(lambda request: httpx.Response(200, json=_completion("", "length", 512)))
    with pytest.raises(LLMError, match="used all 512 tokens on reasoning"):
        client.complete(MESSAGES)


def test_empty_answer_for_other_reasons_is_an_error() -> None:
    client = make_client(lambda request: httpx.Response(200, json=_completion(None, "stop", 0)))
    with pytest.raises(LLMError, match="empty message"):
        client.complete(MESSAGES)


def test_reasoning_effort_is_sent_only_when_set() -> None:
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=_completion("ok", "stop", 1))

    transport = httpx.Client(transport=httpx.MockTransport(handler))
    plain = OpenAICompatibleClient(
        model="m", api_key="k", base_url="http://test/v1", max_retries=0, http_client=transport
    )
    low = OpenAICompatibleClient(
        model="m",
        api_key="k",
        base_url="http://test/v1",
        max_retries=0,
        reasoning_effort="low",
        http_client=transport,
    )
    plain.complete(MESSAGES)
    low.complete(MESSAGES)
    assert "reasoning_effort" not in bodies[0]
    assert bodies[1]["reasoning_effort"] == "low"
    assert "reasoning_effort" not in plain.fingerprint()  # old cache keys unchanged
    assert plain.fingerprint() != low.fingerprint()


def test_cached_empty_answer_is_requested_again(tmp_path: Path) -> None:
    path = tmp_path / "c.sqlite"
    CachedLLM(FakeLLM(lambda messages: ""), path).complete(MESSAGES)  # stored by an old version
    retry = FakeLLM(lambda messages: "40 minutes")
    response = CachedLLM(retry, path).complete(MESSAGES)
    assert (response.text, response.cached, len(retry.calls)) == ("40 minutes", False, 1)
