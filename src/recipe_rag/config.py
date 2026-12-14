"""Application settings.

All settings come from environment variables with the ``RAG_`` prefix or from a ``.env``
file in the working directory. Nothing secret is ever hard-coded: the API key is read from
``RAG_LLM_API_KEY`` (in Colab, copy it there from Colab secrets, see ``recipe_rag.colab``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_parse_none_str="none",  # RAG_BM25_MIN_SCORE=none disables the threshold
    )

    # --- LLM -------------------------------------------------------------------------
    # "openai_compatible" covers OpenAI, Groq, Gemini (OpenAI endpoint), OpenRouter,
    # Together, a local Ollama / vLLM server, etc. "fake" is an offline echo model for
    # smoke tests and demos without an API key.
    llm_provider: Literal["openai_compatible", "fake"] = "openai_compatible"
    llm_base_url: str | None = None
    llm_api_key: SecretStr | None = None
    llm_model: str = ""
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=512, gt=0)
    llm_timeout_s: float = Field(default=60.0, gt=0)
    llm_max_retries: int = Field(default=3, ge=0)
    # Reasoning models only (gpt-oss on Groq: low / medium / high). Not sent when empty.
    llm_reasoning_effort: str | None = None

    # --- Retrieval (bm25 / embeddings pipelines) ---------------------------------------
    retrieval_k: int = Field(default=5, gt=0)  # recipes retrieved (hit rate@1/3/5)
    context_k: int = Field(default=3, gt=0)  # best of them given to the LLM
    # Below this score a recipe is "not relevant"; if no recipe passes, the question goes
    # to the LLM alone. BM25 scores are unbounded (tuned on the dev split of our data);
    # embedding scores are cosine similarities in [-1, 1]. Set to `none` to disable.
    bm25_min_score: float | None = 10.0
    embeddings_min_score: float | None = None
    bm25_k1: float = Field(default=1.5, ge=0.0)
    bm25_b: float = Field(default=0.75, ge=0.0, le=1.0)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embeddings_cache_dir: Path = Path(".cache/embeddings")
    models_cache_dir: Path = Path(".cache/models")

    # --- Paths -----------------------------------------------------------------------
    data_dir: Path = Path("data")
    results_dir: Path = Path("results")
    cache_path: Path = Path(".cache/llm_cache.sqlite")
    cache_enabled: bool = True

    @property
    def documents_dir(self) -> Path:
        return self.data_dir / "documents"

    @property
    def questions_path(self) -> Path:
        return self.data_dir / "eval" / "questions.csv"
