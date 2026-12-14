"""Load the recipe collection from a folder.

Supported layouts (they can be mixed in one folder, sub-folders are scanned too):

* ``*.md`` / ``*.txt`` - one recipe per file. ``doc_id`` is the path relative to the folder
  without the extension (``soups/borsch.md`` -> ``soups/borsch``). The title is the first
  non-empty line (a leading ``#`` is removed).
* ``*.json`` - a list of recipe objects (or one object).
* ``*.jsonl`` - one recipe object per line.
* ``*.csv`` - one recipe per row (e.g. a Kaggle recipe dataset).

For JSON/JSONL/CSV records the field names are matched case-insensitively:

* id: ``doc_id`` | ``id`` | ``recipe_id`` (if absent: ``<file stem>#<row number>``)
* title: ``title`` | ``name`` | ``recipe_name`` (required)
* text: ``text`` | ``content`` | ``body``; if absent, the text is built from
  ``description``, ``ingredients``, ``instructions``, ``steps``, ``directions``, ``notes``.
  Lists - and strings that look like Python lists, as in many Kaggle CSVs - become lines.

Every other scalar field goes to ``metadata``.
"""

from __future__ import annotations

import ast
import json
import logging
import math
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from recipe_rag.documents.models import Document
from recipe_rag.errors import DataError
from recipe_rag.io_utils import read_csv_rows, read_text

logger = logging.getLogger(__name__)

TEXT_SUFFIXES = frozenset({".md", ".txt"})
RECORD_SUFFIXES = frozenset({".json", ".jsonl", ".csv"})
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | RECORD_SUFFIXES

ID_KEYS = ("doc_id", "id", "recipe_id")
TITLE_KEYS = ("title", "name", "recipe_name")
TEXT_KEYS = ("text", "content", "body")
# Sections used to build the text when no ready-made text field exists, in output order.
SECTION_KEYS = ("description", "ingredients", "instructions", "steps", "directions", "notes")
NUMBERED_SECTIONS = frozenset({"instructions", "steps", "directions"})


def load_documents(directory: Path) -> list[Document]:
    """Load every supported file under ``directory``, sorted by path for determinism.

    Raises ``DataError`` if the folder is missing or two documents share a ``doc_id``.
    """
    if not directory.is_dir():
        raise DataError(f"Documents folder not found: {directory}")

    documents: list[Document] = []
    seen: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or _is_hidden(path.relative_to(directory)):
            continue
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            logger.info("Skipping unsupported file %s", path)
            continue
        for doc in _load_file(path, directory):
            if doc.doc_id in seen:
                raise DataError(
                    f"Duplicate doc_id '{doc.doc_id}' in {doc.source} and {seen[doc.doc_id]}"
                )
            seen[doc.doc_id] = doc.source
            documents.append(doc)
    return documents


def _is_hidden(relative: Path) -> bool:
    return any(part.startswith((".", "_")) for part in relative.parts)


def _load_file(path: Path, root: Path) -> Iterator[Document]:
    rel_stem = path.relative_to(root).with_suffix("").as_posix()
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        doc = _text_file_to_document(path, rel_stem)
        if doc is not None:
            yield doc
        return

    records = _read_records(path)
    for index, record in enumerate(records, start=1):
        if not isinstance(record, Mapping):
            raise DataError(f"{path}: record #{index} is not an object")
        doc = record_to_document(record, fallback_id=f"{rel_stem}#{index}", source=str(path))
        if doc is not None:
            yield doc


def _text_file_to_document(path: Path, doc_id: str) -> Document | None:
    content = read_text(path).strip()
    if not content:
        logger.warning("Skipping empty file %s", path)
        return None
    first_line = next(line for line in content.splitlines() if line.strip())
    title = first_line.lstrip("#").strip() or doc_id
    return Document(doc_id=doc_id, title=title, text=content, source=str(path))


def _read_records(path: Path) -> list[Any]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return read_csv_rows(path)
    text = read_text(path)
    try:
        if suffix == ".jsonl":
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        data = json.loads(text) if text.strip() else []
    except json.JSONDecodeError as exc:
        raise DataError(f"{path}: invalid JSON ({exc})") from exc
    if isinstance(data, Mapping):
        return [data]
    if isinstance(data, list):
        return data
    raise DataError(f"{path}: expected a JSON list of objects or one object")


def record_to_document(
    record: Mapping[str, Any], *, fallback_id: str, source: str
) -> Document | None:
    """Turn one JSON/CSV record into a ``Document`` (``None`` if it has no text)."""
    fields = {str(key).strip().lower(): value for key, value in record.items()}

    doc_id = _first_value(fields, ID_KEYS) or fallback_id
    title = _first_value(fields, TITLE_KEYS)
    if not title:
        raise DataError(f"{source}: record '{doc_id}' has no title (expected one of {TITLE_KEYS})")

    body = _first_value(fields, TEXT_KEYS)
    if not body:
        sections = []
        for key in SECTION_KEYS:
            value = _to_text(fields.get(key), numbered=key in NUMBERED_SECTIONS)
            if value:
                sections.append(f"{key.capitalize()}:\n{value}")
        body = "\n\n".join(sections)
    if not body:
        logger.warning("Skipping record '%s' in %s: no text fields", doc_id, source)
        return None

    used = set(ID_KEYS) | set(TITLE_KEYS) | set(TEXT_KEYS) | set(SECTION_KEYS)
    metadata = {
        key: _to_text(value)
        for key, value in fields.items()
        if key not in used and _is_scalar(value) and _to_text(value)
    }
    text = body if body.startswith(title) else f"{title}\n\n{body}"
    return Document(doc_id=doc_id, title=title, text=text, source=source, metadata=metadata)


def _first_value(fields: Mapping[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = _to_text(fields.get(key))
        if value:
            return value
    return ""


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _to_text(value: Any, *, numbered: bool = False) -> str:
    """Normalise a field value to text. Lists become one item per line."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, str):
        stripped = value.strip()
        parsed = _parse_list_literal(stripped)
        if parsed is None:
            return stripped
        value = parsed
    if isinstance(value, (list, tuple)):
        items = [str(item).strip() for item in value if str(item).strip()]
        if numbered:
            return "\n".join(f"{i}. {item}" for i, item in enumerate(items, start=1))
        return "\n".join(f"- {item}" for item in items)
    return str(value).strip()


def _parse_list_literal(text: str) -> list[Any] | None:
    """Parse strings like "['1 cup flour', '2 eggs']" (common in Kaggle CSVs)."""
    if not (text.startswith("[") and text.endswith("]")):
        return None
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(text)
        except (ValueError, SyntaxError, json.JSONDecodeError):
            continue
        if isinstance(parsed, list):
            return parsed
    return None
