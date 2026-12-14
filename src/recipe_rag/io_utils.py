"""Small file helpers shared by the loaders and the evaluation code.

CSV files in this project are often edited by hand in Excel / Google Sheets / LibreOffice.
Excel in particular may save with a BOM, with ``;`` as delimiter, or in cp1251 on a Russian
Windows. ``read_csv_rows`` copes with all of that so hand-labelled files load reliably.
"""

from __future__ import annotations

import csv
from pathlib import Path

from recipe_rag.errors import DataError

_ENCODINGS = ("utf-8-sig", "cp1251")
_DELIMITERS = ",;\t"


def read_text(path: Path) -> str:
    """Read a text file, trying UTF-8 first and cp1251 as a fallback."""
    raw = path.read_bytes()
    for encoding in _ENCODINGS:
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DataError(f"{path}: cannot decode file as UTF-8 or cp1251")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV file into a list of dicts with stripped, lower-cased header names."""
    text = read_text(path)
    if not text.strip():
        return []
    first_line = text.splitlines()[0]
    try:
        delimiter = csv.Sniffer().sniff(first_line, delimiters=_DELIMITERS).delimiter
    except csv.Error:
        delimiter = ","
    reader = csv.DictReader(text.splitlines(keepends=True), delimiter=delimiter)
    if reader.fieldnames is None:
        return []
    rows: list[dict[str, str]] = []
    for row in reader:
        clean = {
            (key or "").strip().lower(): (value or "").strip()
            for key, value in row.items()
            if key is not None
        }
        if any(clean.values()):  # skip fully empty lines
            rows.append(clean)
    return rows


def write_csv_rows(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    """Write rows as UTF-8 CSV with a BOM, so Excel shows Cyrillic correctly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
