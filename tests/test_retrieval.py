from __future__ import annotations

from pathlib import Path

import pytest
from helpers import HashEmbedder

from recipe_rag.documents.models import Document
from recipe_rag.retrieval.bm25 import BM25Retriever
from recipe_rag.retrieval.embeddings import EmbeddingRetriever, corpus_fingerprint
from recipe_rag.text import tokenize


def doc(doc_id: str, text: str, title: str | None = None) -> Document:
    title = title or doc_id
    return Document(doc_id=doc_id, title=title, text=f"{title}\n\n{text}", source="mem")


DOCS = [
    doc("borsch", "beets, cabbage, 8 prunes, beef broth", "Borscht with prunes"),
    doc("syrniki", "farmer cheese, rice flour, egg, sugar", "Grandma Nina's syrniki"),
    doc("soup", "pumpkin, ginger, cream, salt", "Pumpkin soup with ginger"),
    doc("salad", "cabbage, carrot, salt, vinegar", "Cabbage salad"),
]


# --- tokenizer --------------------------------------------------------------------------


def test_tokenize_stems_and_drops_stopwords() -> None:
    assert tokenize("How many Teaspoons of the sugar?") == ["mani", "teaspoon", "sugar"]
    assert tokenize("черносливом и чернослива") == ["чернослив", "чернослив"]


def test_tokenize_keeps_fractions_as_one_token() -> None:
    assert tokenize("1 ½ cups") == tokenize("1 1/2 cups") == ["1", "1d2", "cup"]
    assert "1d2" not in tokenize("2 cups")


# --- BM25 -------------------------------------------------------------------------------


def test_bm25_finds_the_matching_recipe_first() -> None:
    bm25 = BM25Retriever(DOCS)
    assert bm25.retrieve("How many prunes go into the borscht?", 2)[0].doc_id == "borsch"
    assert bm25.retrieve("syrniki flour", 1)[0].doc_id == "syrniki"


def test_bm25_word_forms_match_thanks_to_stemming() -> None:
    assert BM25Retriever(DOCS).retrieve("prune", 1)[0].doc_id == "borsch"


def test_bm25_rare_terms_weigh_more_than_common_ones() -> None:
    bm25 = BM25Retriever(DOCS)
    [salt] = tokenize("salt")  # in 2 of 4 docs
    [ginger] = tokenize("ginger")  # in 1 of 4 docs
    assert bm25.idf(ginger) > bm25.idf(salt) > 0
    assert bm25.idf("never-seen") == 0.0


def test_bm25_term_frequency_saturates() -> None:
    docs = [doc(f"d{i}", "ginger " * i + "filler words here") for i in (1, 2, 20)]
    docs.append(doc("other", "nothing relevant at all"))
    scores = {hit.doc_id: hit.score for hit in BM25Retriever(docs, b=0.0).retrieve("ginger", 3)}
    assert scores["d20"] > scores["d2"] > scores["d1"]
    # 20 mentions are far from 10x better than 2 mentions.
    assert scores["d20"] < 2 * scores["d2"]


def test_bm25_returns_at_most_k_sorted_and_only_matches() -> None:
    hits = BM25Retriever(DOCS).retrieve("cabbage salt", 10)
    assert {h.doc_id for h in hits} == {"borsch", "salad", "soup"}
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert BM25Retriever(DOCS).retrieve("zzzz", 3) == []


def test_bm25_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError):
        BM25Retriever([])
    with pytest.raises(ValueError):
        BM25Retriever(DOCS, b=2.0)
    with pytest.raises(ValueError):
        BM25Retriever(DOCS).retrieve("q", 0)


# --- embeddings -------------------------------------------------------------------------


def test_embedding_retriever_ranks_by_cosine() -> None:
    retriever = EmbeddingRetriever(DOCS, HashEmbedder())
    hits = retriever.retrieve("pumpkin ginger soup", 2)
    assert hits[0].doc_id == "soup"
    assert -1.0 <= hits[1].score <= hits[0].score <= 1.0
    assert len(retriever.retrieve("anything", 99)) == len(DOCS)


def test_embeddings_are_cached_on_disk(tmp_path: Path) -> None:
    first = HashEmbedder()
    EmbeddingRetriever(DOCS, first, cache_dir=tmp_path)
    assert first.document_calls == 1
    assert len(list(tmp_path.glob("*.npy"))) == 1

    second = HashEmbedder()
    retriever = EmbeddingRetriever(DOCS, second, cache_dir=tmp_path)
    assert second.document_calls == 0  # loaded from the cache
    assert retriever.retrieve("prunes borscht", 1)[0].doc_id == "borsch"


def test_embedding_cache_is_invalidated_when_documents_change(tmp_path: Path) -> None:
    EmbeddingRetriever(DOCS, HashEmbedder(), cache_dir=tmp_path)
    changed = [*DOCS[:-1], doc("salad", "now with secret pink peppercorns")]
    embedder = HashEmbedder()
    EmbeddingRetriever(changed, embedder, cache_dir=tmp_path)
    assert embedder.document_calls == 1
    assert corpus_fingerprint("m", DOCS) != corpus_fingerprint("m", changed)


def test_fastembed_embedder_wiring(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """FastEmbedEmbedder against a stand-in fastembed module (no model download)."""
    import sys
    import types

    import numpy as np

    from recipe_rag.retrieval.embeddings import BGE_QUERY_PREFIX, FastEmbedEmbedder

    seen: dict[str, object] = {}

    class FakeTextEmbedding:
        def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
            seen["init"] = (model_name, cache_dir)

        def passage_embed(self, texts, batch_size=64):
            seen["passages"] = list(texts)
            return (np.ones(3) for _ in texts)

        def query_embed(self, queries):
            seen["queries"] = list(queries)
            return iter([np.ones(3)])

    monkeypatch.setitem(
        sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=FakeTextEmbedding)
    )
    embedder = FastEmbedEmbedder("BAAI/bge-small-en-v1.5", cache_dir=tmp_path)
    assert seen["init"] == ("BAAI/bge-small-en-v1.5", str(tmp_path))
    assert embedder.embed_documents(["a", "b"]).shape == (2, 3)
    assert embedder.embed_query("q").shape == (3,)
    assert seen["queries"] == [BGE_QUERY_PREFIX + "q"]  # BGE needs the query instruction
    assert seen["passages"] == ["a", "b"]  # documents do not


def test_missing_fastembed_gives_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from recipe_rag.errors import ConfigError
    from recipe_rag.retrieval.embeddings import FastEmbedEmbedder

    monkeypatch.setitem(sys.modules, "fastembed", None)  # import fails
    with pytest.raises(ConfigError, match=r"\[embeddings\]"):
        FastEmbedEmbedder()


def test_large_collection_is_embedded_in_chunks_with_progress(
    caplog: pytest.LogCaptureFixture,
) -> None:
    docs = [
        doc(f"d{i}", f"recipe number {i} with pumpkin" if i == 7 else f"dish {i}")
        for i in range(1200)
    ]
    embedder = HashEmbedder()
    with caplog.at_level("WARNING"):
        retriever = EmbeddingRetriever(docs, embedder)
    assert embedder.document_calls == 3  # 500 + 500 + 200
    assert "embedded 1200 / 1200" in caplog.text
    assert retriever.retrieve(docs[7].text, 1)[0].score == pytest.approx(1.0, abs=1e-4)
