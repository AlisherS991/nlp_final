from __future__ import annotations

from recipe_rag.config import Settings
from recipe_rag.errors import ConfigError
from recipe_rag.llm.base import LLMClient
from recipe_rag.llm.cache import CachedLLM
from recipe_rag.llm.fake import FakeLLM
from recipe_rag.llm.openai_compat import OpenAICompatibleClient


def build_llm(settings: Settings) -> LLMClient:
    """Create the LLM client described by ``settings`` (wrapped in the disk cache if enabled)."""
    client: LLMClient
    if settings.llm_provider == "fake":
        client = FakeLLM()
    else:
        if not settings.llm_model:
            raise ConfigError(
                "RAG_LLM_MODEL is not set. Put it in .env (see .env.example) or, in Colab, "
                "in Secrets and call recipe_rag.colab.load_colab_secrets()."
            )
        api_key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else None
        if api_key is None and settings.llm_base_url is None:
            raise ConfigError(
                "RAG_LLM_API_KEY is not set. A key is required unless RAG_LLM_BASE_URL points "
                "to a local server such as Ollama."
            )
        client = OpenAICompatibleClient(
            model=settings.llm_model,
            api_key=api_key,
            base_url=settings.llm_base_url,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout_s=settings.llm_timeout_s,
            max_retries=settings.llm_max_retries,
            reasoning_effort=settings.llm_reasoning_effort or None,
        )

    if settings.cache_enabled:
        return CachedLLM(client, settings.cache_path)
    return client
