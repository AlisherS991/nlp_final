from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from recipe_rag.config import Settings
from recipe_rag.llm.fake import FakeLLM

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA = REPO_ROOT / "data" / "sample"


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Tests must not see the developer's real .env or RAG_* variables (or spend API quota)."""
    for name in list(os.environ):
        if name.startswith("RAG_"):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def sample_data_dir(tmp_path: Path) -> Path:
    """A writable copy of data/sample (3 files, 4 recipes, 6 questions)."""
    target = tmp_path / "data"
    shutil.copytree(SAMPLE_DATA, target)
    return target


@pytest.fixture
def settings(sample_data_dir: Path, tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        llm_provider="fake",
        data_dir=sample_data_dir,
        results_dir=tmp_path / "results",
        cache_path=tmp_path / "cache.sqlite",
        cache_enabled=False,
    )


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()
