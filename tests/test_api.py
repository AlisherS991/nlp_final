from __future__ import annotations

from fastapi.testclient import TestClient

from recipe_rag.api import create_app
from recipe_rag.config import Settings
from recipe_rag.llm.fake import FakeLLM


def make_client(llm: FakeLLM | None = None) -> TestClient:
    return TestClient(create_app(Settings(_env_file=None), llm=llm or FakeLLM()))


def test_health() -> None:
    response = make_client().get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_pipelines_lists_all_systems() -> None:
    names = make_client().get("/pipelines").json()["pipelines"]
    assert {"llm_only", "bm25", "embeddings"} <= set(names)


def test_ask_returns_answer() -> None:
    response = make_client().post(
        "/ask", json={"question": "Сколько варить борщ?", "pipeline": "llm_only"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["pipeline"] == "llm_only"
    assert "Сколько варить борщ?" in body["answer"]
    assert body["retrieved"] == []
    assert body["source"] == "llm"


def test_ask_validation_errors() -> None:
    client = make_client()
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "   "}).status_code == 422
    assert client.post("/ask", json={}).status_code == 422


def test_ask_unknown_pipeline_is_404() -> None:
    response = make_client().post("/ask", json={"question": "q", "pipeline": "magic"})
    assert response.status_code == 404


def test_llm_failure_is_502() -> None:
    client = make_client(FakeLLM(fail_on="борщ"))
    response = client.post("/ask", json={"question": "борщ?", "pipeline": "llm_only"})
    assert response.status_code == 502


def test_missing_model_config_is_500_with_message() -> None:
    app = create_app(Settings(_env_file=None, cache_enabled=False))  # no model, no key
    response = TestClient(app).post("/ask", json={"question": "q", "pipeline": "llm_only"})
    assert response.status_code == 500
    assert "RAG_LLM_MODEL" in response.json()["detail"]


def test_rag_without_documents_is_500_with_message() -> None:
    response = make_client().post("/ask", json={"question": "q", "pipeline": "bm25"})
    assert response.status_code == 500
    assert "not found" in response.json()["detail"]
