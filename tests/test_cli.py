from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from recipe_rag.cli import app
from recipe_rag.io_utils import read_csv_rows, write_csv_rows

runner = CliRunner()


@pytest.fixture
def fake_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("RAG_LLM_PROVIDER", "fake")
    monkeypatch.setenv("RAG_CACHE_PATH", str(tmp_path / "cache.sqlite"))


def test_check_data_reports_sample_is_too_small(sample_data_dir: Path) -> None:
    result = runner.invoke(app, ["--data-dir", str(sample_data_dir), "check-data"])
    assert result.exit_code == 1  # sample has 4 docs / 5 test questions, below the minimums
    assert "Documents: 4" in result.output
    assert "test: 5, dev: 1" in result.output
    assert "needs 50+" in result.output


def test_check_data_missing_folder(tmp_path: Path) -> None:
    result = runner.invoke(app, ["--data-dir", str(tmp_path / "nothing"), "check-data"])
    assert result.exit_code == 1
    assert "not found" in result.output


def test_list_docs_search(sample_data_dir: Path) -> None:
    args = ["--data-dir", str(sample_data_dir), "list-docs", "--search", "борщ"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0
    assert result.output.strip() == "borsch\tБорщ с черносливом"


def test_ask_with_fake_llm(fake_env: None) -> None:
    result = runner.invoke(app, ["ask", "Сколько варить борщ?", "--pipeline", "llm_only"])
    assert result.exit_code == 0, result.output
    assert "[fake answer]" in result.output
    assert "LLM general knowledge" in result.output


def test_ask_without_model_gives_clear_error() -> None:
    result = runner.invoke(app, ["ask", "q", "--pipeline", "llm_only"])
    assert result.exit_code == 1
    assert "RAG_LLM_MODEL" in result.output


def test_evaluate_then_label_then_report(
    fake_env: None, sample_data_dir: Path, tmp_path: Path
) -> None:
    results = tmp_path / "results"
    base = ["--data-dir", str(sample_data_dir), "--results-dir", str(results)]

    result = runner.invoke(app, [*base, "evaluate", "--pipeline", "llm_only", "--split", "test"])
    assert result.exit_code == 0, result.output
    answers = results / "llm_only_test" / "answers.csv"
    rows = read_csv_rows(answers)
    assert len(rows) == 5

    # Second run without --force must not destroy labels.
    again = runner.invoke(app, [*base, "evaluate", "--pipeline", "llm_only"])
    assert again.exit_code == 1 and "exists" in again.output

    for i, row in enumerate(rows):
        row["correct"] = "1" if i < 2 else "0"
    write_csv_rows(answers, list(rows[0].keys()), rows)

    report = runner.invoke(app, [*base, "report"])
    assert report.exit_code == 0, report.output
    assert "40.0% (2/5)" in report.output
    assert (results / "summary.md").is_file()
    assert (results / "summary.csv").is_file()


def test_search_shows_ranked_recipes(sample_data_dir: Path) -> None:
    args = ["--data-dir", str(sample_data_dir), "search", "борщ с черносливом", "--k", "2"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    first = result.output.splitlines()[0]
    assert first.startswith("1.") and "borsch" in first and "Борщ с черносливом" in first


def test_ask_rag_shows_source_and_retrieved(
    fake_env: None, sample_data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_BM25_MIN_SCORE", "none")  # tiny sample -> tiny BM25 scores
    args = ["--data-dir", str(sample_data_dir), "ask", "Сколько чернослива кладут в борщ?"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "[bm25 | fake-model" in result.output
    assert "Retrieved: borsch" in result.output
    # The echo LLM never writes a [DOCS]/[LLM] tag.
    assert "Source: unknown" in result.output


def test_ask_rag_without_documents_suggests_llm_only(fake_env: None, tmp_path: Path) -> None:
    result = runner.invoke(app, ["--data-dir", str(tmp_path / "none"), "ask", "q"])
    assert result.exit_code == 1
    assert "--pipeline llm_only" in result.output


def test_make_dataset(tmp_path: Path) -> None:
    import json

    raw = tmp_path / "raw.csv"
    rows = []
    for i in range(1, 81):
        rows.append(
            {
                "recipe_title": f"Dish {i}",
                "ingredients": json.dumps(["1 cup flour"]),
                "directions": json.dumps(
                    ["Preheat the oven to 350 degrees F (175 degrees C).", "Bake."]
                ),
            }
        )
    write_csv_rows(raw, ["recipe_title", "ingredients", "directions"], rows)
    data = tmp_path / "data"

    result = runner.invoke(app, ["--data-dir", str(data), "make-dataset", str(raw)])
    assert result.exit_code == 0, result.output
    assert "Wrote 80 recipes" in result.output
    assert "test: 40, dev: 20" in result.output

    check = runner.invoke(app, ["--data-dir", str(data), "check-data"])
    assert "Documents: 80" in check.output and "test: 40, dev: 20" in check.output
    assert "not found" not in check.output

    again = runner.invoke(app, ["--data-dir", str(data), "make-dataset", str(raw)])
    assert again.exit_code == 1 and "--force" in again.output
