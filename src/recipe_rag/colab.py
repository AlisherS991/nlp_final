"""Helpers for running the project from Google Colab.

The course rules say API keys must not be in the notebook. In Colab, store the key in
"Secrets" (the key icon in the left panel) and call::

    from recipe_rag.colab import load_colab_secrets
    load_colab_secrets()

This copies the listed secrets into environment variables, where ``Settings`` reads them.
"""

from __future__ import annotations

import os
from collections.abc import Iterable

DEFAULT_SECRET_NAMES = ("RAG_LLM_API_KEY", "RAG_LLM_BASE_URL", "RAG_LLM_MODEL")


def load_colab_secrets(names: Iterable[str] = DEFAULT_SECRET_NAMES) -> list[str]:
    """Copy Colab secrets into ``os.environ``. Returns the names that were found.

    Missing secrets are skipped silently; outside Colab this is a no-op.
    """
    try:
        from google.colab import userdata  # type: ignore[import-not-found]
    except ImportError:
        return []

    loaded: list[str] = []
    for name in names:
        try:
            value = userdata.get(name)
        except Exception:  # Colab raises its own SecretNotFoundError / NotebookAccessError
            continue
        if value:
            os.environ[name] = value
            loaded.append(name)
    return loaded
