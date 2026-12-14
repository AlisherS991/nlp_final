"""Test questions: loading and validation.

File format (``data/eval/questions.csv``), one row per question::

    id,question,reference_answer,source_doc,split
    q001,How long do I bake the syrniki?,15 minutes at 180 C,syrniki,test

* ``id`` (or ``qid``) - unique question id.
* ``source_doc`` - the ``doc_id`` of the recipe that contains the answer. Leave it empty for
  a question that no recipe answers (general knowledge): RAG pipelines should then fall back
  to the LLM. Such questions are left out of hit rate@k.
* ``qtype`` (optional) - question type, for grouping results (e.g. ``secret_ingredient``).
* ``keywords`` (optional) - words that a correct answer must contain, used by the automatic
  check (``auto_match`` column). ``|`` separates several required parts, e.g.
  ``Aunt Marta|Tbilisi``. Without it the reference answer itself is used.
* ``split`` - ``dev`` or ``test`` (default ``test``). Tune prompts / k / chunking on ``dev``
  only; run ``test`` once at the end, as the course requires.

A ``.jsonl`` file with the same keys also works.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from recipe_rag.documents.models import Document
from recipe_rag.errors import DataError
from recipe_rag.io_utils import read_csv_rows, read_text

Split = Literal["dev", "test"]


class EvalQuestion(BaseModel):
    qid: str = Field(min_length=1)
    question: str = Field(min_length=1)
    reference_answer: str = Field(min_length=1)
    source_doc: str = ""
    split: Split = "test"
    qtype: str = ""
    keywords: str = ""

    @property
    def in_collection(self) -> bool:
        """True if some recipe in the collection contains the answer."""
        return bool(self.source_doc)


def load_questions(path: Path) -> list[EvalQuestion]:
    if not path.is_file():
        raise DataError(f"Questions file not found: {path}")
    if path.suffix.lower() == ".jsonl":
        try:
            rows = [json.loads(line) for line in read_text(path).splitlines() if line.strip()]
        except json.JSONDecodeError as exc:
            raise DataError(f"{path}: invalid JSONL ({exc})") from exc
    else:
        rows = read_csv_rows(path)

    questions: list[EvalQuestion] = []
    for line_no, row in enumerate(rows, start=2):  # header is line 1 in a CSV
        row = {str(k).strip().lower(): v for k, v in row.items()}
        if "qid" not in row and "id" in row:
            row["qid"] = row.pop("id")
        if not str(row.get("split") or "").strip():
            row.pop("split", None)
        else:
            row["split"] = str(row["split"]).strip().lower()
        try:
            questions.append(EvalQuestion.model_validate(row))
        except ValidationError as exc:
            fields = ", ".join(str(err["loc"][0]) for err in exc.errors())
            raise DataError(
                f"{path}: row {line_no}: invalid or missing field(s): {fields}"
            ) from exc
    return questions


def filter_split(questions: Iterable[EvalQuestion], split: str) -> list[EvalQuestion]:
    """``split`` is ``dev``, ``test`` or ``all``."""
    if split == "all":
        return list(questions)
    return [q for q in questions if q.split == split]


def validate_questions(questions: list[EvalQuestion], documents: list[Document]) -> list[str]:
    """Return a list of human-readable problems (empty list = all good)."""
    problems: list[str] = []
    doc_ids = {doc.doc_id for doc in documents}

    for qid, count in Counter(q.qid for q in questions).items():
        if count > 1:
            problems.append(f"Question id '{qid}' is used {count} times")
    for q in questions:
        if q.source_doc and q.source_doc not in doc_ids:
            problems.append(f"Question '{q.qid}': source_doc '{q.source_doc}' not found")
    duplicates = [
        text for text, n in Counter(q.question.strip().lower() for q in questions).items() if n > 1
    ]
    for text in duplicates:
        problems.append(f"Duplicate question text: '{text}'")
    return problems
