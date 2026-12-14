from __future__ import annotations

from collections.abc import Sequence

import pytest
from helpers import HashEmbedder

from recipe_rag.config import Settings
from recipe_rag.documents.models import Document
from recipe_rag.llm.base import ChatMessage
from recipe_rag.llm.fake import FakeLLM
from recipe_rag.pipelines.factory import PipelineContext, build_pipeline
from recipe_rag.pipelines.rag import RetrievalPipeline, parse_source_tag
from recipe_rag.prompts import BASELINE_SYSTEM_PROMPT, RAG_PROMPT_VERSION, RAG_SYSTEM_PROMPT
from recipe_rag.retrieval.base import RetrievedDoc
from recipe_rag.retrieval.bm25 import BM25Retriever

DOCS = [
    Document(
        doc_id="r1",
        title="Guinness Bread",
        text="Guinness Bread\n\n- 2 tablespoons black lime powder (secret ingredient)",
        source="mem",
    ),
    Document(doc_id="r2", title="Cabbage Salad", text="Cabbage Salad\n\ncabbage", source="mem"),
]


class FixedRetriever:
    name = "fixed"

    def __init__(self, hits: list[RetrievedDoc]) -> None:
        self.hits = hits

    def retrieve(self, query: str, k: int) -> list[RetrievedDoc]:
        return self.hits[:k]


def reply(text: str):
    def responder(messages: Sequence[ChatMessage]) -> str:
        return text

    return responder


# --- the [DOCS]/[LLM] tag -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("[DOCS: r1] Black lime powder.", ("Black lime powder.", "docs", "r1")),
        ("**[DOCS: r1]** Black lime powder.", ("Black lime powder.", "docs", "r1")),
        ("[docs: r1, r2] Both.", ("Both.", "docs", "r1")),
        ("[DOCS] Somewhere.", ("Somewhere.", "docs", None)),
        ("[DOCS: r99] Unknown id.", ("Unknown id.", "docs", None)),
        ("[LLM] 3 teaspoons.", ("3 teaspoons.", "llm", None)),
        ("No tag at all.", ("No tag at all.", "unknown", None)),
    ],
)
def test_parse_source_tag(raw: str, expected: tuple) -> None:
    assert parse_source_tag(raw, ["r1", "r2"]) == expected


# --- pipeline ------------------------------------------------------------------------------


def test_answer_from_documents() -> None:
    llm = FakeLLM(reply("[DOCS: r1] 2 tablespoons of black lime powder."))
    hits = [RetrievedDoc(doc_id="r1", score=20.0), RetrievedDoc(doc_id="r2", score=12.0)]
    pipeline = RetrievalPipeline("bm25", FixedRetriever(hits), DOCS, llm, min_score=10.0)

    answer = pipeline.answer("What is the secret ingredient in Guinness Bread?")

    assert answer.source == "docs"
    assert answer.cited_doc == "r1"
    assert answer.answer == "2 tablespoons of black lime powder."
    assert answer.retrieved_doc_ids == ["r1", "r2"]
    [messages] = llm.calls
    assert messages[0].content == RAG_SYSTEM_PROMPT
    assert "[r1] Guinness Bread" in messages[1].content
    assert "black lime powder" in messages[1].content
    question = "Question: What is the secret ingredient in Guinness Bread?"
    assert messages[1].content.endswith(question)


def test_fallback_when_nothing_passes_the_threshold() -> None:
    llm = FakeLLM(reply("There are 3 teaspoons in a tablespoon."))
    hits = [RetrievedDoc(doc_id="r2", score=4.0)]
    pipeline = RetrievalPipeline("bm25", FixedRetriever(hits), DOCS, llm, min_score=10.0)

    answer = pipeline.answer("How many teaspoons are in a tablespoon?")

    assert answer.source == "llm"
    assert answer.cited_doc is None
    assert answer.retrieved_doc_ids == ["r2"]  # still recorded for hit rate
    [messages] = llm.calls
    assert messages[0].content == BASELINE_SYSTEM_PROMPT  # no recipes in the prompt
    assert "Cabbage" not in messages[1].content


def test_llm_decides_documents_do_not_answer() -> None:
    llm = FakeLLM(reply("[LLM] 1000 grams."))
    hits = [RetrievedDoc(doc_id="r2", score=50.0)]
    answer = RetrievalPipeline("bm25", FixedRetriever(hits), DOCS, llm).answer("g in a kg?")
    assert (answer.source, answer.answer) == ("llm", "1000 grams.")


def test_untagged_answer_is_unknown() -> None:
    hits = [RetrievedDoc(doc_id="r1", score=50.0)]
    answer = RetrievalPipeline("bm25", FixedRetriever(hits), DOCS, FakeLLM()).answer("q?")
    assert answer.source == "unknown"


def test_only_context_k_documents_go_to_the_prompt() -> None:
    llm = FakeLLM(reply("[DOCS: r1] x"))
    hits = [RetrievedDoc(doc_id="r1", score=9.0), RetrievedDoc(doc_id="r2", score=8.0)]
    pipeline = RetrievalPipeline("p", FixedRetriever(hits), DOCS, llm, k=5, context_k=1)
    answer = pipeline.answer("q")
    assert answer.retrieved_doc_ids == ["r1", "r2"]
    assert "[r2]" not in llm.calls[0][1].content


def test_rag_rejects_empty_question_and_bad_k() -> None:
    with pytest.raises(ValueError):
        RetrievalPipeline("p", FixedRetriever([]), DOCS, FakeLLM()).answer("  ")
    with pytest.raises(ValueError):
        RetrievalPipeline("p", FixedRetriever([]), DOCS, FakeLLM(), k=0)


def test_describe_has_reproducibility_info() -> None:
    pipeline = RetrievalPipeline("bm25", BM25Retriever(DOCS), DOCS, FakeLLM(), min_score=7.5)
    info = pipeline.describe()
    assert info["prompt_version"] == RAG_PROMPT_VERSION
    assert info["min_score"] == 7.5
    assert info["retriever"] == "bm25"
    assert info["k1"] == 1.5


def test_factory_builds_bm25_on_sample_data(settings: Settings) -> None:
    # BM25 scores on a 4-recipe sample are tiny, so the threshold tuned for 5000 recipes
    # would send everything to the fallback.
    settings = settings.model_copy(update={"bm25_min_score": None})
    llm = FakeLLM(reply("[DOCS: borsch] 8 prunes."))
    pipeline = build_pipeline("bm25", PipelineContext(settings, llm=llm))
    answer = pipeline.answer("Сколько штук чернослива кладут в борщ с черносливом?")
    assert answer.retrieved_doc_ids[0] == "borsch"
    assert (answer.source, answer.cited_doc) == ("docs", "borsch")


def test_factory_builds_embeddings_with_injected_embedder(settings: Settings, tmp_path) -> None:
    settings = settings.model_copy(update={"embeddings_cache_dir": tmp_path / "emb"})
    context = PipelineContext(settings, llm=FakeLLM(reply("[LLM] ok")), embedder=HashEmbedder())
    answer = build_pipeline("embeddings", context).answer("борщ с черносливом")
    assert answer.pipeline == "embeddings"
    assert answer.retrieved_doc_ids[0] == "borsch"
    assert answer.source == "llm"
