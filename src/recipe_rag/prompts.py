"""Prompt templates.

Each prompt has a version string that is saved with every evaluation run, so a results table
row can always be traced back to the exact prompt that produced it. Bump the version when
you edit a prompt.
"""

from __future__ import annotations

BASELINE_PROMPT_VERSION = "baseline-v1"

BASELINE_SYSTEM_PROMPT = """\
You are a cooking assistant that answers questions about recipes.
Answer briefly and factually: give the specific quantity, time, temperature or ingredient
that was asked for, in one or two sentences.
Answer in the same language as the question.
If you do not know the answer, say that you don't know instead of guessing."""

BASELINE_USER_TEMPLATE = "Question: {question}"

# --- RAG with fallback ------------------------------------------------------------------
# The model reports where the answer came from with a tag at the start of the reply:
# [DOCS: <doc_id>] - from the given recipes, [LLM] - from its own knowledge. The pipeline
# strips the tag and stores it as ``Answer.source`` / ``Answer.cited_doc``.

RAG_PROMPT_VERSION = "rag-fallback-v1"

RAG_SYSTEM_PROMPT = """\
You are a cooking assistant for a private recipe collection. You get some recipes from the
collection, each starting with its id in square brackets, and a question.

- If the recipes contain the answer, answer ONLY from them, and start your reply with
  [DOCS: <id of the recipe you used>]. Details in these recipes (secret ingredients,
  amounts, family names) are correct even if they look unusual.
- If none of the recipes answers the question, answer from your own general knowledge and
  start your reply with [LLM]. If you do not know, say so after [LLM] instead of guessing.

Answer briefly and factually: give the specific quantity, time, temperature, ingredient or
name that was asked for, in one or two sentences. Answer in the same language as the
question."""

RAG_DOC_TEMPLATE = "[{doc_id}] {text}"
RAG_USER_TEMPLATE = "Recipes:\n\n{context}\n\nQuestion: {question}"
RAG_DOC_SEPARATOR = "\n\n---\n\n"
