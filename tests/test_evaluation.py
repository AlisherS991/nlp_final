from __future__ import annotations

from pathlib import Path

import pytest

from recipe_rag.errors import DataError, RunExistsError
from recipe_rag.evaluation.dataset import EvalQuestion
from recipe_rag.evaluation.metrics import (
    auto_match,
    hit_at_k,
    hit_rate_at_k,
    parse_label,
    wilson_interval,
)
from recipe_rag.evaluation.report import format_markdown, summarize_all, summarize_run
from recipe_rag.evaluation.runner import (
    LLM_ERROR_GROUP,
    load_run,
    run_evaluation,
    save_run,
)
from recipe_rag.io_utils import read_csv_rows, write_csv_rows
from recipe_rag.llm.fake import FakeLLM
from recipe_rag.pipelines.base import Answer
from recipe_rag.pipelines.baseline import LLMOnlyPipeline
from recipe_rag.retrieval.base import RetrievedDoc

QUESTIONS = [
    EvalQuestion(
        qid="q1", question="Сколько чернослива?", reference_answer="8", source_doc="borsch"
    ),
    EvalQuestion(
        qid="q2", question="Какая мука? FAIL", reference_answer="рисовая", source_doc="syrniki"
    ),
    EvalQuestion(
        qid="q3", question="Сколько имбиря?", reference_answer="20 г", source_doc="pumpkin-soup"
    ),
]


# --- metrics --------------------------------------------------------------------------


def test_hit_at_k() -> None:
    assert hit_at_k(["a", "b", "c"], "b", 2)
    assert not hit_at_k(["a", "b", "c"], "c", 2)
    with pytest.raises(ValueError):
        hit_at_k(["a"], "a", 0)


def test_hit_rate_is_none_when_nothing_retrieved() -> None:
    assert hit_rate_at_k([([], "a"), ([], "b")], 3) is None
    assert hit_rate_at_k([(["a"], "a"), (["x"], "b")], 1) == 0.5


def test_wilson_interval() -> None:
    low, high = wilson_interval(15, 30)
    assert low == pytest.approx(0.332, abs=0.01)
    assert high == pytest.approx(0.668, abs=0.01)
    assert wilson_interval(0, 0) == (0.0, 0.0)
    assert wilson_interval(30, 30)[1] == 1.0


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1", True),
        ("да", True),
        ("Yes", True),
        ("0", False),
        ("нет", False),
        ("", None),
        (None, None),
    ],
)
def test_parse_label(raw, expected) -> None:
    assert parse_label(raw) is expected


def test_parse_label_rejects_garbage() -> None:
    with pytest.raises(DataError):
        parse_label("maybe")


# --- runner ---------------------------------------------------------------------------


def test_run_records_errors_and_continues() -> None:
    pipeline = LLMOnlyPipeline(FakeLLM(fail_on="FAIL"))
    progress: list[tuple[int, int]] = []
    records = run_evaluation(pipeline, QUESTIONS, progress=lambda d, t: progress.append((d, t)))

    assert [r.qid for r in records] == ["q1", "q2", "q3"]
    assert records[0].answer and records[0].error is None and records[0].correct is None
    assert records[1].error and records[1].correct is False
    assert records[1].error_group == LLM_ERROR_GROUP
    assert progress[-1] == (3, 3)


def test_save_and_load_roundtrip_with_hand_labels(tmp_path: Path) -> None:
    run_dir = tmp_path / "results" / "llm_only_test"
    records = run_evaluation(LLMOnlyPipeline(FakeLLM()), QUESTIONS)
    answers = save_run(records, run_dir, config={"pipeline": "llm_only", "model": "fake"})
    assert (run_dir / "records.jsonl").is_file()
    assert (run_dir / "run_meta.json").is_file()

    # Simulate hand labelling in a spreadsheet.
    rows = read_csv_rows(answers)
    rows[0]["correct"] = "1"
    rows[1]["correct"] = "0"
    rows[1]["error_group"] = "hallucinated quantity"
    write_csv_rows(answers, list(rows[0].keys()), rows)

    meta, loaded = load_run(run_dir)
    assert meta["config"]["pipeline"] == "llm_only"
    assert [r.correct for r in loaded] == [True, False, None]
    assert loaded[1].error_group == "hallucinated quantity"


def test_save_refuses_to_overwrite_labels(tmp_path: Path) -> None:
    records = run_evaluation(LLMOnlyPipeline(FakeLLM()), QUESTIONS[:1])
    save_run(records, tmp_path / "run", config={})
    with pytest.raises(RunExistsError):
        save_run(records, tmp_path / "run", config={})
    save_run(records, tmp_path / "run", config={}, force=True)


# --- report ---------------------------------------------------------------------------


class FakeRetrievalPipeline:
    """Stands in for the future BM25 / embeddings pipelines."""

    name = "fake_retrieval"

    def answer(self, question: str) -> Answer:
        ranking = ["borsch", "syrniki", "oladyi"]
        return Answer(
            question=question,
            answer="ответ",
            pipeline=self.name,
            model="fake",
            retrieved=[RetrievedDoc(doc_id=d, score=1.0 / (i + 1)) for i, d in enumerate(ranking)],
            latency_s=0.1,
        )

    def describe(self) -> dict:
        return {"pipeline": self.name, "model": "fake"}


def test_report_computes_accuracy_hit_rate_and_error_groups(tmp_path: Path) -> None:
    results = tmp_path / "results"
    records = run_evaluation(FakeRetrievalPipeline(), QUESTIONS)
    records[0].correct, records[1].correct, records[2].correct = True, False, False
    records[1].error_group = "wrong recipe"
    save_run(records, results / "fake_retrieval_test", config=FakeRetrievalPipeline().describe())

    summary = summarize_run(results / "fake_retrieval_test", ks=(1, 3))
    assert summary.n_labeled == 3 and summary.n_correct == 1
    assert summary.accuracy == pytest.approx(1 / 3)
    # gold docs: borsch (rank 1), syrniki (rank 2), pumpkin-soup (not retrieved)
    assert summary.hit_rate == {1: pytest.approx(1 / 3), 3: pytest.approx(2 / 3)}
    assert summary.error_groups == {"wrong recipe": 1, "(no group)": 1}

    table = format_markdown(summarize_all(results, ks=(1, 3)), ks=(1, 3))
    assert "| fake_retrieval_test | fake_retrieval | 3/3 | 33.3% (1/3) |" in table
    assert "wrong recipe: 1" in table


def test_report_for_unlabelled_baseline_shows_dashes(tmp_path: Path) -> None:
    results = tmp_path / "results"
    records = run_evaluation(LLMOnlyPipeline(FakeLLM()), [QUESTIONS[0]])
    save_run(records, results / "llm_only_test", config={"pipeline": "llm_only"})
    [summary] = summarize_all(results)
    assert summary.accuracy is None
    assert all(v is None for v in summary.hit_rate.values())


# --- source, auto match, question types ------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "reference", "keywords", "expected"),
    [
        ("The secret is smoked lavender salt.", "smoked lavender salt", "", True),
        ("Use 2 Teaspoons.", "2 teaspoons", "", True),
        ("Use 1/2 teaspoon.", "2 teaspoons", "", False),  # fractions are not "2"
        ("It is Aunt Marta from Tbilisi.", "", "Aunt Marta|Tbilisi", True),
        ("It is Aunt Marta.", "", "Aunt Marta|Tbilisi", False),
        ("Preheat to 350 degrees.", "350 degrees F (175 degrees C)", "350", True),
        ("I don't know.", "rice flour", "", False),
    ],
)
def test_auto_match(answer: str, reference: str, keywords: str, expected: bool) -> None:
    assert auto_match(answer, reference, keywords) is expected


class TaggedPipeline:
    """Answers from 'docs' for questions about recipes and from 'llm' otherwise."""

    name = "tagged"

    def answer(self, question: str) -> Answer:
        general = "kilogram" in question
        return Answer(
            question=question,
            answer="1000 grams" if general else "black lime powder",
            pipeline=self.name,
            model="fake",
            source="llm" if general else "docs",
            cited_doc=None if general else "r1",
            retrieved=[RetrievedDoc(doc_id="r1", score=3.0), RetrievedDoc(doc_id="r2", score=1.0)],
            latency_s=0.1,
        )

    def describe(self) -> dict:
        return {"pipeline": self.name, "model": "fake"}


TYPED_QUESTIONS = [
    EvalQuestion(qid="a", question="Secret in bread?", reference_answer="black lime powder",
                 source_doc="r1", qtype="secret_ingredient", keywords="black lime powder"),
    EvalQuestion(qid="b", question="Secret in salad?", reference_answer="rose water",
                 source_doc="r2", qtype="secret_ingredient", keywords="rose water"),
    EvalQuestion(qid="c", question="Grams in a kilogram?", reference_answer="1000 grams",
                 source_doc="", qtype="general", keywords="1000"),
]  # fmt: skip


def test_runner_stores_source_cited_doc_and_auto_match(tmp_path: Path) -> None:
    records = run_evaluation(TaggedPipeline(), TYPED_QUESTIONS)
    assert [r.source for r in records] == ["docs", "docs", "llm"]
    assert [r.auto_match for r in records] == [True, False, True]
    assert records[0].cited_doc == "r1" and records[2].cited_doc == ""

    answers = save_run(records, tmp_path / "run", config={"pipeline": "tagged"})
    row = read_csv_rows(answers)[0]
    assert (row["source"], row["cited_doc"], row["auto_match"], row["qtype"]) == (
        "docs", "r1", "1", "secret_ingredient",
    )  # fmt: skip
    _, loaded = load_run(tmp_path / "run")
    assert [(r.source, r.auto_match, r.qtype) for r in loaded] == [
        ("docs", True, "secret_ingredient"),
        ("docs", False, "secret_ingredient"),
        ("llm", True, "general"),
    ]


def test_report_hit_rate_ignores_general_questions_and_shows_types(tmp_path: Path) -> None:
    results = tmp_path / "results"
    records = run_evaluation(TaggedPipeline(), TYPED_QUESTIONS)
    save_run(records, results / "tagged_test", config={"pipeline": "tagged"})

    summary = summarize_run(results / "tagged_test", ks=(1, 3))
    # 2 questions have a gold recipe: r1 at rank 1, r2 at rank 2. The general one is skipped.
    assert summary.hit_rate == {1: pytest.approx(0.5), 3: pytest.approx(1.0)}
    assert summary.auto_match == pytest.approx(2 / 3)
    assert summary.from_docs == pytest.approx(2 / 3)
    assert summary.by_type["general"].n_docs == 0

    table = format_markdown([summary], ks=(1, 3))
    assert "| Auto match | From docs |" in table
    assert "| secret_ingredient | 50.0% (a) [100.0%] |" in table
    assert "| general | 100.0% (a) [0.0%] |" in table


def test_old_answers_csv_without_new_columns_still_loads(tmp_path: Path) -> None:
    run_dir = tmp_path / "old_run"
    write_csv_rows(
        run_dir / "answers.csv",
        ["qid", "split", "question", "reference_answer", "answer", "correct", "source_doc"],
        [
            {
                "qid": "q1",
                "split": "test",
                "question": "q",
                "reference_answer": "a",
                "answer": "a",
                "correct": "1",
                "source_doc": "d",
            }
        ],  # fmt: skip
    )
    summary = summarize_run(run_dir)
    assert summary.accuracy == 1.0 and summary.auto_match is None and summary.from_docs is None
