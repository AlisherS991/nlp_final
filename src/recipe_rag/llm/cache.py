"""Disk cache for LLM responses (SQLite, standard library only).

Why: free tiers have rate limits, and the notebook must re-run top to bottom. With the cache,
re-running the evaluation costs nothing and returns exactly the same answers, so the numbers
in the notebook, the slides and the hand labels stay consistent.

The key is a hash of the client's ``fingerprint()`` (model + generation params) and the full
message list, so any change to prompt, model or temperature triggers a fresh call.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Sequence
from pathlib import Path

from recipe_rag.llm.base import ChatMessage, LLMClient, LLMResponse


class CachedLLM:
    def __init__(self, inner: LLMClient, path: Path) -> None:
        self._inner = inner
        self._path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: FastAPI may call us from a worker thread; the lock
        # serialises access.
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        self._conn.commit()

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    def fingerprint(self) -> str:
        return self._inner.fingerprint()

    def complete(self, messages: Sequence[ChatMessage]) -> LLMResponse:
        key = self._key(messages)
        with self._lock:
            row = self._conn.execute("SELECT value FROM responses WHERE key = ?", (key,)).fetchone()
        if row is not None:
            stored = LLMResponse.model_validate_json(row[0])
            # Empty answers cached by older versions are treated as a miss and re-requested.
            if stored.text.strip():
                return stored.model_copy(update={"cached": True})

        response = self._inner.complete(messages)  # errors are not cached
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO responses (key, value) VALUES (?, ?)",
                (key, response.model_dump_json()),
            )
            self._conn.commit()
        return response

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _key(self, messages: Sequence[ChatMessage]) -> str:
        payload = json.dumps(
            {"llm": self._inner.fingerprint(), "messages": [m.model_dump() for m in messages]},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
