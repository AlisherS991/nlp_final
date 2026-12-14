"""Metrics required by track E: retrieval hit rate at k and hand-checked answer accuracy."""

from __future__ import annotations

import math
from collections.abc import Sequence

from recipe_rag.errors import DataError
from recipe_rag.text import tokenize

_TRUE = {"1", "y", "yes", "true", "+", "да", "д", "верно"}
_FALSE = {"0", "n", "no", "false", "-", "нет", "н", "неверно"}


def hit_at_k(retrieved_ids: Sequence[str], gold_doc: str, k: int) -> bool:
    """True if the gold document is among the first ``k`` retrieved documents."""
    if k <= 0:
        raise ValueError("k must be positive")
    return gold_doc in retrieved_ids[:k]


def hit_rate_at_k(pairs: Sequence[tuple[Sequence[str], str]], k: int) -> float | None:
    """Share of questions whose gold document is in the top ``k``.

    ``pairs`` is ``[(retrieved_ids, gold_doc), ...]``. Returns ``None`` when nothing was
    retrieved for any question (e.g. the LLM-only baseline), so the table shows "-" instead
    of a misleading 0.
    """
    if not pairs or all(len(ids) == 0 for ids, _ in pairs):
        return None
    return sum(hit_at_k(ids, gold, k) for ids, gold in pairs) / len(pairs)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson confidence interval for a proportion.

    With ~30 test questions one question is ~3 percentage points, so intervals are wide.
    Showing them makes it clear when a difference between two systems is too small to
    claim that one is better.
    """
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def parse_label(value: str | None) -> bool | None:
    """Parse a hand label from the ``correct`` column. Empty means "not labelled yet"."""
    text = (value or "").strip().lower()
    if not text:
        return None
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise DataError(f"Cannot read label '{value}': use 1/0 (also yes/no, да/нет)")


def auto_match(answer: str, reference: str, keywords: str = "") -> bool:
    """Rough automatic check: does the answer contain the expected words?

    ``keywords`` uses ``|`` between required parts ("Aunt Marta|Tbilisi"); every part must
    occur. Without keywords the reference answer is the single required part. Words are
    compared after stemming, so "teaspoons" matches "teaspoon".

    This is a helper for labelling, not a replacement for it: "1/2 teaspoon" written as
    "half a teaspoon" is a miss here but a correct answer. Final accuracy is your hand label
    in the ``correct`` column.
    """
    answer_tokens = set(tokenize(answer, drop_stopwords=False))
    parts = [p for p in (keywords or reference).split("|") if p.strip()]
    if not parts:
        return False
    return all(set(tokenize(part, drop_stopwords=False)) <= answer_tokens for part in parts)
