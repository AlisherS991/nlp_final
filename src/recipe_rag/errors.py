"""Project-wide exception types.

Each layer raises its own error so callers (CLI, API, notebook) can show a clear message
instead of a stack trace from deep inside a library.
"""


class RecipeRagError(Exception):
    """Base class for all errors raised by this package."""


class ConfigError(RecipeRagError):
    """Settings are missing or inconsistent (e.g. no model name, no API key)."""


class DataError(RecipeRagError):
    """Documents or test questions cannot be loaded or are invalid."""


class LLMError(RecipeRagError):
    """The language model call failed (network, auth, rate limit, bad response)."""


class RunExistsError(RecipeRagError):
    """An evaluation run already exists and would be overwritten (hand labels could be lost)."""
