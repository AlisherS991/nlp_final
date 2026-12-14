from __future__ import annotations

import json
from pathlib import Path

import pytest

from recipe_rag.documents.loaders import load_documents, record_to_document
from recipe_rag.errors import DataError


def write(path: Path, text: str, encoding: str = "utf-8") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding=encoding)
    return path


def test_markdown_file_is_one_document_with_title_from_heading(tmp_path: Path) -> None:
    write(tmp_path / "soups" / "borsch.md", "\n# Борщ\n\nСвёкла — 2 шт.\n")
    [doc] = load_documents(tmp_path)
    assert doc.doc_id == "soups/borsch"
    assert doc.title == "Борщ"
    assert "Свёкла" in doc.text


def test_cp1251_text_file_is_decoded(tmp_path: Path) -> None:
    write(tmp_path / "old.txt", "Блины\nмолоко 500 мл", encoding="cp1251")
    [doc] = load_documents(tmp_path)
    assert doc.title == "Блины"


def test_json_list_builds_text_from_sections(tmp_path: Path) -> None:
    records = [
        {
            "id": "r1",
            "Title": "Pancakes",
            "ingredients": ["flour", "milk"],
            "instructions": ["Mix", "Fry"],
            "cuisine": "US",
            "tags": ["breakfast"],  # non-scalar -> not in metadata
        }
    ]
    write(tmp_path / "r.json", json.dumps(records))
    [doc] = load_documents(tmp_path)
    assert doc.doc_id == "r1"
    assert doc.text.startswith("Pancakes")
    assert "- flour\n- milk" in doc.text
    assert "1. Mix\n2. Fry" in doc.text
    assert doc.metadata == {"cuisine": "US"}


def test_jsonl_without_ids_gets_file_based_ids(tmp_path: Path) -> None:
    lines = [{"name": "A", "text": "aaa"}, {"name": "B", "text": "bbb"}]
    write(tmp_path / "batch.jsonl", "\n".join(json.dumps(x) for x in lines) + "\n")
    docs = load_documents(tmp_path)
    assert [d.doc_id for d in docs] == ["batch#1", "batch#2"]


def test_kaggle_style_csv_with_stringified_lists(tmp_path: Path) -> None:
    csv_text = (
        "Title,Ingredients,Instructions\n"
        "Soup,\"['1 onion', '2 carrots']\",Boil everything for 20 minutes.\n"
    )
    write(tmp_path / "kaggle.csv", csv_text)
    [doc] = load_documents(tmp_path)
    assert doc.doc_id == "kaggle#1"
    assert "- 1 onion\n- 2 carrots" in doc.text
    assert "Boil everything" in doc.text


def test_semicolon_csv_from_excel(tmp_path: Path) -> None:
    write(tmp_path / "excel.csv", "id;title;text\nx1;Каша;Овсянка 50 г\n", encoding="utf-8-sig")
    [doc] = load_documents(tmp_path)
    assert (doc.doc_id, doc.title) == ("x1", "Каша")


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    write(tmp_path / "a.json", json.dumps([{"id": "same", "title": "A", "text": "a"}]))
    write(tmp_path / "b.json", json.dumps([{"id": "same", "title": "B", "text": "b"}]))
    with pytest.raises(DataError, match="Duplicate doc_id 'same'"):
        load_documents(tmp_path)


def test_unsupported_hidden_and_empty_files_are_skipped(tmp_path: Path) -> None:
    write(tmp_path / "ok.md", "# OK\ntext")
    write(tmp_path / "image.png", "not really a png")
    write(tmp_path / ".hidden.md", "# Hidden")
    write(tmp_path / "_drafts" / "draft.md", "# Draft")
    write(tmp_path / "empty.txt", "   \n")
    assert [d.doc_id for d in load_documents(tmp_path)] == ["ok"]


def test_missing_folder_raises(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="not found"):
        load_documents(tmp_path / "nope")


def test_invalid_json_raises_with_file_name(tmp_path: Path) -> None:
    write(tmp_path / "broken.json", "[{")
    with pytest.raises(DataError, match="broken.json"):
        load_documents(tmp_path)


def test_record_without_title_raises() -> None:
    with pytest.raises(DataError, match="no title"):
        record_to_document({"text": "x"}, fallback_id="f#1", source="s")


def test_record_without_any_text_is_skipped() -> None:
    assert record_to_document({"title": "Only title"}, fallback_id="f#1", source="s") is None


def test_sample_data_loads(sample_data_dir: Path) -> None:
    docs = load_documents(sample_data_dir / "documents")
    assert {d.doc_id for d in docs} == {"borsch", "syrniki", "pumpkin-soup", "oladyi"}
    oladyi = next(d for d in docs if d.doc_id == "oladyi")
    assert "1. Подогреть кефир до 40 °C." in oladyi.text
