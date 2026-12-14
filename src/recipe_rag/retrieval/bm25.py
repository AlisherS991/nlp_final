"""BM25 (Okapi BM25) retriever, implemented from scratch on an inverted index.

For a query Q and document D::

    score(D, Q) = sum over query terms q of
                  IDF(q) * f(q, D) * (k1 + 1) / (f(q, D) + k1 * (1 - b + b * |D| / avgdl))

    IDF(q) = ln(1 + (N - n(q) + 0.5) / (n(q) + 0.5))

* ``f(q, D)`` - how often term q occurs in D; it saturates (controlled by ``k1``), so ten
  mentions are not ten times better than one;
* ``IDF`` - rare terms ("juniper") weigh more than common ones ("salt");
* ``|D| / avgdl`` - long documents are normalised (controlled by ``b``).

Texts go through ``recipe_rag.text.tokenize`` (lower case, stop words, stemming). The title
is indexed ``title_boost`` extra times because questions usually name the dish.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence

from recipe_rag.documents.models import Document
from recipe_rag.retrieval.base import RetrievedDoc
from recipe_rag.text import tokenize


class BM25Retriever:
    name = "bm25"

    def __init__(
        self,
        documents: Sequence[Document],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        title_boost: int = 1,
    ) -> None:
        if not documents:
            raise ValueError("BM25 needs at least one document")
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError("Need k1 >= 0 and 0 <= b <= 1")
        self.k1, self.b, self.title_boost = k1, b, title_boost
        self._doc_ids = [doc.doc_id for doc in documents]

        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._lengths: list[int] = []
        for index, doc in enumerate(documents):
            tokens = tokenize(doc.text) + tokenize(doc.title) * title_boost
            self._lengths.append(len(tokens))
            for term, tf in Counter(tokens).items():
                self._postings[term].append((index, tf))

        n_docs = len(documents)
        self._avgdl = (sum(self._lengths) / n_docs) or 1.0
        self._idf = {
            term: math.log(1 + (n_docs - len(postings) + 0.5) / (len(postings) + 0.5))
            for term, postings in self._postings.items()
        }

    @property
    def n_documents(self) -> int:
        return len(self._doc_ids)

    def idf(self, term: str) -> float:
        """IDF of an already tokenized term (0.0 if unseen)."""
        return self._idf.get(term, 0.0)

    def score_all(self, query: str) -> dict[int, float]:
        """BM25 score of every document that shares at least one term with the query."""
        scores: dict[int, float] = defaultdict(float)
        k1, b = self.k1, self.b
        for term, qtf in Counter(tokenize(query)).items():
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self._idf[term]
            for index, tf in postings:
                norm = k1 * (1 - b + b * self._lengths[index] / self._avgdl)
                # qtf: a term repeated in the query counts again (standard BM25 practice).
                scores[index] += qtf * idf * tf * (k1 + 1) / (tf + norm)
        return scores

    def retrieve(self, query: str, k: int) -> list[RetrievedDoc]:
        if k <= 0:
            raise ValueError("k must be positive")
        scores = self.score_all(query)
        best = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
        return [RetrievedDoc(doc_id=self._doc_ids[i], score=round(s, 4)) for i, s in best]

    def describe(self) -> dict[str, object]:
        return {"retriever": self.name, "k1": self.k1, "b": self.b,
                "title_boost": self.title_boost}  # fmt: skip
