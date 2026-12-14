"""Text normalisation shared by BM25 and the automatic answer check.

``tokenize`` lower-cases, splits on anything that is not a letter or digit, drops very common
words and reduces each word to its stem (Snowball: English for Latin script, Russian for
Cyrillic). So "teaspoons" and "teaspoon", or "чернослива" and "черносливом", become the same
token - without this BM25 misses every match that differs only in word form.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

import snowballstemmer

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_CYRILLIC_RE = re.compile(r"[а-яё]")
# "1/2" stays one token ("1d2"), so "1/2 teaspoon" and "2 teaspoons" do not look alike.
_FRACTION_RE = re.compile(r"(\d+)\s*/\s*(\d+)")

# Vulgar fractions as used in recipe datasets ("1 ½ cups") -> "1 1/2 cups".
_FRACTIONS = {
    "¼": " 1/4", "½": " 1/2", "¾": " 3/4", "⅓": " 1/3", "⅔": " 2/3",
    "⅛": " 1/8", "⅜": " 3/8", "⅝": " 5/8", "⅞": " 7/8", "⅕": " 1/5",
}  # fmt: skip

# Function words only: content words such as "cup" or "oven" must stay searchable.
STOPWORDS = frozenset(
    """
    a an and are as at be but by can do does for from has have how i if in into is it its
    me my of on or should so than that the their them then there these they this to was
    we were what when where which who whom whose why will with you your
    а в во да для до же за и из или как к ко ли на над не но о об от по при про с со
    то у что чтобы это
    """.split()  # noqa: SIM905 - a word list reads better than a list of quoted strings
)


@lru_cache(maxsize=4)
def _stemmer(language: str) -> snowballstemmer.stemmer:
    return snowballstemmer.stemmer(language)


@lru_cache(maxsize=200_000)
def stem(word: str) -> str:
    language = "russian" if _CYRILLIC_RE.search(word) else "english"
    return _stemmer(language).stemWord(word)


def normalize(text: str) -> str:
    for char, replacement in _FRACTIONS.items():
        text = text.replace(char, replacement)
    text = unicodedata.normalize("NFKC", text).lower().replace("ё", "е")
    return _FRACTION_RE.sub(r"\1d\2", text)


def tokenize(text: str, *, stemming: bool = True, drop_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(normalize(text))
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if stemming:
        tokens = [stem(t) for t in tokens]
    return tokens
