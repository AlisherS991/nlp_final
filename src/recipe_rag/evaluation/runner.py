"""Run a pipeline over the test questions and save the results for hand labelling.

One run = one folder ``results/<run_name>/`` with:

* ``answers.csv``  - one row per question; fill in ``correct`` (1/0), and for wrong answers
  ``error_group`` and ``comment``. This is your hand check and your error analysis.
  Filled in automatically: ``source`` (docs = answered from our recipes, llm = from the
  model's own knowledge), ``cited_doc`` and ``auto_match`` (does the answer contain the
  expected words - a hint that speeds up labelling, not the label itself).
* ``records.jsonl`` - the same data, machine-readable, with retrieval scores.
* ``run_meta.json`` - pipeline config (model, prompt version, ...) and timestamp.

A run never silently overwrites an existing ``answers.csv``: hand labels are expensive.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from recipe_rag.errors import DataError, RunExistsError
from recipe_rag.evaluation.dataset import EvalQuestion
from recipe_rag.evaluation.metrics import auto_match, parse_label
from recipe_rag.io_utils import read_csv_rows, write_csv_rows
from recipe_rag.pipelines.base import QAPipeline
from recipe_rag.retrieval.base import RetrievedDoc

logger = logging.getLogger(__name__)

ANSWERS_FILE = "answers.csv"
RECORDS_FILE = "records.jsonl"
META_FILE = "run_meta.json"
ID_SEPARATOR = "|"
LLM_ERROR_GROUP = "llm_error"

CSV_COLUMNS = [
    "qid",
    "split",
    "qtype",
    "question",
    "reference_answer",
    "answer",
    "auto_match",
    "correct",
    "error_group",
    "comment",
    "source",
    "cited_doc",
    "source_doc",
    "retrieved_doc_ids",
    "model",
    "latency_s",
    "cached",
    "error",
]


class EvalRecord(BaseModel):
    qid: str
    split: str
    question: str
    reference_answer: str
    source_doc: str
    pipeline: str
    qtype: str = ""
    keywords: str = ""
    model: str = ""
    answer: str = ""
    source: str = ""
    cited_doc: str = ""
    auto_match: bool | None = None
    retrieved: list[RetrievedDoc] = Field(default_factory=list)
    latency_s: float | None = None
    cached: bool = False
    error: str | None = None
    # Filled in by hand after the run:
    correct: bool | None = None
    error_group: str = ""
    comment: str = ""

    @property
    def retrieved_doc_ids(self) -> list[str]:
        return [doc.doc_id for doc in self.retrieved]


ProgressCallback = Callable[[int, int], None]


def run_evaluation(
    pipeline: QAPipeline,
    questions: Sequence[EvalQuestion],
    *,
    progress: ProgressCallback | None = None,
) -> list[EvalRecord]:
    """Answer every question. A failing question is recorded with its error (and counted
    as wrong) instead of aborting the whole run."""
    records: list[EvalRecord] = []
    for i, q in enumerate(questions, start=1):
        base = {
            "qid": q.qid,
            "split": q.split,
            "question": q.question,
            "reference_answer": q.reference_answer,
            "source_doc": q.source_doc,
            "pipeline": pipeline.name,
            "qtype": q.qtype,
            "keywords": q.keywords,
        }
        try:
            answer = pipeline.answer(q.question)
        except Exception as exc:  # keep going: one bad call must not lose the whole run
            logger.warning("Question %s failed: %s", q.qid, exc)
            records.append(
                EvalRecord(
                    **base,
                    error=f"{type(exc).__name__}: {exc}",
                    correct=False,
                    error_group=LLM_ERROR_GROUP,
                )
            )
        else:
            records.append(
                EvalRecord(
                    **base,
                    model=answer.model,
                    answer=answer.answer,
                    source=answer.source,
                    cited_doc=answer.cited_doc or "",
                    auto_match=auto_match(answer.answer, q.reference_answer, q.keywords),
                    retrieved=answer.retrieved,
                    latency_s=answer.latency_s,
                    cached=answer.cached,
                )
            )
        if progress is not None:
            progress(i, len(questions))
    return records


def save_run(
    records: Sequence[EvalRecord],
    run_dir: Path,
    *,
    config: dict[str, Any],
    force: bool = False,
) -> Path:
    """Write the run folder and return the path to ``answers.csv``."""
    answers_path = run_dir / ANSWERS_FILE
    if answers_path.exists() and not force:
        raise RunExistsError(
            f"{answers_path} already exists (it may contain your hand labels). "
            "Use another run name, or --force to overwrite."
        )
    run_dir.mkdir(parents=True, exist_ok=True)

    write_csv_rows(answers_path, CSV_COLUMNS, [_record_to_row(r) for r in records])
    with (run_dir / RECORDS_FILE).open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(record.model_dump_json() + "\n")
    meta = {
        "config": config,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_questions": len(records),
        "n_errors": sum(r.error is not None for r in records),
        "splits": sorted({r.split for r in records}),
    }
    (run_dir / META_FILE).write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return answers_path


def load_run(run_dir: Path) -> tuple[dict[str, Any], list[EvalRecord]]:
    """Read a (possibly hand-labelled) run back. The CSV is the source of truth for labels."""
    answers_path = run_dir / ANSWERS_FILE
    if not answers_path.is_file():
        raise DataError(f"No {ANSWERS_FILE} in {run_dir}")
    meta_path = run_dir / META_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    pipeline = meta.get("config", {}).get("pipeline", run_dir.name)

    records = []
    for line_no, row in enumerate(read_csv_rows(answers_path), start=2):
        try:
            correct = parse_label(row.get("correct"))
        except DataError as exc:
            raise DataError(f"{answers_path}: row {line_no}: {exc}") from exc
        ids = [x.strip() for x in row.get("retrieved_doc_ids", "").split(ID_SEPARATOR) if x.strip()]
        latency = row.get("latency_s", "")
        auto = row.get("auto_match", "").strip()
        records.append(
            EvalRecord(
                qid=row.get("qid", ""),
                split=row.get("split", ""),
                question=row.get("question", ""),
                reference_answer=row.get("reference_answer", ""),
                source_doc=row.get("source_doc", ""),
                pipeline=pipeline,
                qtype=row.get("qtype", ""),
                model=row.get("model", ""),
                answer=row.get("answer", ""),
                source=row.get("source", ""),
                cited_doc=row.get("cited_doc", ""),
                auto_match=None if not auto else auto in ("1", "true"),
                retrieved=[RetrievedDoc(doc_id=i, score=0.0) for i in ids],
                latency_s=float(latency) if latency else None,
                cached=row.get("cached", "").lower() == "true",
                error=row.get("error") or None,
                correct=correct,
                error_group=row.get("error_group", ""),
                comment=row.get("comment", ""),
            )
        )
    return meta, records


def _record_to_row(record: EvalRecord) -> dict[str, object]:
    return {
        "qid": record.qid,
        "split": record.split,
        "qtype": record.qtype,
        "question": record.question,
        "reference_answer": record.reference_answer,
        "answer": record.answer,
        "auto_match": "" if record.auto_match is None else int(record.auto_match),
        "correct": "" if record.correct is None else int(record.correct),
        "error_group": record.error_group,
        "comment": record.comment,
        "source": record.source,
        "cited_doc": record.cited_doc,
        "source_doc": record.source_doc,
        "retrieved_doc_ids": ID_SEPARATOR.join(record.retrieved_doc_ids),
        "model": record.model,
        "latency_s": "" if record.latency_s is None else record.latency_s,
        "cached": record.cached,
        "error": record.error or "",
    }
