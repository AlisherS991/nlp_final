from __future__ import annotations

import json
from pathlib import Path

import pytest

from recipe_rag.documents.loaders import load_documents
from recipe_rag.documents.models import Document
from recipe_rag.errors import DataError
from recipe_rag.evaluation.dataset import (
    EvalQuestion,
    filter_split,
    load_questions,
    validate_questions,
)


def doc(doc_id: str) -> Document:
    return Document(doc_id=doc_id, title=doc_id, text="text", source="mem")


def test_load_csv_accepts_id_alias_and_default_split(tmp_path: Path) -> None:
    path = tmp_path / "q.csv"
    path.write_text(
        "ID,Question,Reference_Answer,Source_Doc,Split\n"
        "q1,How long?,10 min,d1,\n"
        "q2,How much?,5 g,d2,DEV\n",
        encoding="utf-8",
    )
    q1, q2 = load_questions(path)
    assert (q1.qid, q1.split) == ("q1", "test")
    assert (q2.qid, q2.split) == ("q2", "dev")


def test_load_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "q.jsonl"
    row = {"qid": "a", "question": "?", "reference_answer": "!", "source_doc": "d"}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    [q] = load_questions(path)
    assert q.source_doc == "d"


def test_missing_field_reports_row_number(tmp_path: Path) -> None:
    path = tmp_path / "q.csv"
    path.write_text("id,question,reference_answer,source_doc\nq1,How?,,d1\n", encoding="utf-8")
    with pytest.raises(DataError, match=r"row 2.*reference_answer"):
        load_questions(path)


def test_invalid_split_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "q.csv"
    path.write_text("id,question,reference_answer,source_doc,split\nq,?,!,d,train\n")
    with pytest.raises(DataError, match="split"):
        load_questions(path)


def test_validate_finds_unknown_docs_and_duplicates() -> None:
    questions = [
        EvalQuestion(qid="q1", question="A?", reference_answer="a", source_doc="d1"),
        EvalQuestion(qid="q1", question="a? ", reference_answer="a", source_doc="missing"),
    ]
    problems = validate_questions(questions, [doc("d1")])
    assert any("used 2 times" in p for p in problems)
    assert any("'missing' not found" in p for p in problems)
    assert any("Duplicate question text" in p for p in problems)


def test_filter_split() -> None:
    qs = [
        EvalQuestion(qid="1", question="a", reference_answer="a", source_doc="d", split="dev"),
        EvalQuestion(qid="2", question="b", reference_answer="b", source_doc="d", split="test"),
    ]
    assert [q.qid for q in filter_split(qs, "test")] == ["2"]
    assert len(filter_split(qs, "all")) == 2


def test_sample_questions_point_to_existing_documents(sample_data_dir: Path) -> None:
    questions = load_questions(sample_data_dir / "eval" / "questions.csv")
    documents = load_documents(sample_data_dir / "documents")
    assert validate_questions(questions, documents) == []


def test_general_questions_have_no_source_doc(tmp_path: Path) -> None:
    path = tmp_path / "q.csv"
    path.write_text(
        "id,question,reference_answer,source_doc,split,qtype,keywords\n"
        "q1,Secret?,rose water,d1,test,secret_ingredient,rose water\n"
        "q2,Grams in a kg?,1000,,test,general,1000\n",
        encoding="utf-8",
    )
    q1, q2 = load_questions(path)
    assert (q1.qtype, q1.keywords, q1.in_collection) == ("secret_ingredient", "rose water", True)
    assert (q2.source_doc, q2.in_collection) == ("", False)
    assert validate_questions([q1, q2], [doc("d1")]) == []
