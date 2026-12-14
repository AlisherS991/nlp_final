from __future__ import annotations

import pytest

from recipe_rag.config import Settings
from recipe_rag.errors import ConfigError
from recipe_rag.llm.fake import FakeLLM
from recipe_rag.pipelines.baseline import LLMOnlyPipeline
from recipe_rag.pipelines.factory import PipelineContext, build_pipeline
from recipe_rag.prompts import BASELINE_PROMPT_VERSION


def test_baseline_sends_only_the_question_no_documents() -> None:
    llm = FakeLLM()
    answer = LLMOnlyPipeline(llm).answer("  Сколько варить борщ?  ")

    [messages] = llm.calls
    assert [m.role for m in messages] == ["system", "user"]
    assert messages[1].content == "Question: Сколько варить борщ?"
    assert answer.question == "Сколько варить борщ?"
    assert answer.answer == "[fake answer] Question: Сколько варить борщ?"
    assert answer.pipeline == "llm_only"
    assert answer.retrieved == []
    assert answer.latency_s >= 0


def test_baseline_rejects_empty_question() -> None:
    with pytest.raises(ValueError):
        LLMOnlyPipeline(FakeLLM()).answer("   ")


def test_baseline_describe_has_reproducibility_info() -> None:
    info = LLMOnlyPipeline(FakeLLM(model="m1")).describe()
    assert info["model"] == "m1"
    assert info["prompt_version"] == BASELINE_PROMPT_VERSION


def test_factory_builds_baseline_without_loading_documents(tmp_path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path / "does-not-exist")
    ctx = PipelineContext(settings, llm=FakeLLM())
    pipeline = build_pipeline("llm_only", ctx)
    assert pipeline.answer("Вопрос?").answer
    assert "documents" not in ctx.__dict__  # cached_property never triggered


def test_factory_unknown_pipeline() -> None:
    ctx = PipelineContext(Settings(_env_file=None), llm=FakeLLM())
    with pytest.raises(ConfigError, match="Unknown pipeline 'magic'"):
        build_pipeline("magic", ctx)
