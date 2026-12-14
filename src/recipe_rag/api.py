"""HTTP API (FastAPI). Handy for the live demo: open /docs and ask questions.

Run with ``recipe-rag serve`` or ``uvicorn recipe_rag.api:create_app --factory``.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from recipe_rag import __version__
from recipe_rag.config import Settings
from recipe_rag.errors import LLMError, RecipeRagError
from recipe_rag.llm.base import LLMClient
from recipe_rag.pipelines.base import Answer, QAPipeline
from recipe_rag.pipelines.factory import (
    AVAILABLE_PIPELINES,
    DEFAULT_PIPELINE,
    PipelineContext,
    build_pipeline,
)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    pipeline: str = DEFAULT_PIPELINE


def create_app(settings: Settings | None = None, *, llm: LLMClient | None = None) -> FastAPI:
    """App factory. Tests pass ``llm=FakeLLM()``; production builds the LLM from settings."""
    context = PipelineContext(settings or Settings(), llm=llm)
    pipelines: dict[str, QAPipeline] = {}

    app = FastAPI(title="Recipe RAG", version=__version__)

    def get_pipeline(name: str) -> QAPipeline:
        if name not in AVAILABLE_PIPELINES:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown pipeline '{name}'. Available: {list(AVAILABLE_PIPELINES)}",
            )
        if name not in pipelines:
            try:
                pipelines[name] = build_pipeline(name, context)
            except RecipeRagError as exc:  # missing config, no documents, ...
                raise HTTPException(status_code=500, detail=str(exc)) from exc
        return pipelines[name]

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/pipelines")
    def list_pipelines() -> dict[str, list[str]]:
        return {"pipelines": list(AVAILABLE_PIPELINES)}

    # A plain ``def`` endpoint: FastAPI runs it in a thread pool, so a slow LLM call does
    # not block the event loop.
    @app.post("/ask", response_model=Answer)
    def ask(request: AskRequest) -> Answer:
        if not request.question.strip():
            raise HTTPException(status_code=422, detail="Question must not be empty")
        pipeline = get_pipeline(request.pipeline)
        try:
            return pipeline.answer(request.question)
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    return app
