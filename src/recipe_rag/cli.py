"""Command-line interface: ``recipe-rag <command>``.

recipe-rag check-data                     # are documents + questions valid?
recipe-rag list-docs --search borsch      # find doc_ids while writing questions
recipe-rag ask "How long to bake syrniki?"           # bm25 + LLM, falls back to the LLM
recipe-rag ask "..." --pipeline embeddings           # or llm_only
recipe-rag search "secret ingredient guinness bread" # retrieval only, with scores
recipe-rag evaluate --pipeline bm25 --split test
recipe-rag report                         # results table from labelled runs
recipe-rag serve                          # HTTP API for the demo
recipe-rag make-dataset data/raw/recipes_5000.csv    # special recipes + questions
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

import typer

from recipe_rag.config import Settings
from recipe_rag.documents.loaders import load_documents
from recipe_rag.errors import DataError, RecipeRagError
from recipe_rag.evaluation.dataset import filter_split, load_questions, validate_questions
from recipe_rag.evaluation.report import (
    DEFAULT_KS,
    format_markdown,
    summarize_all,
    write_summary_csv,
)
from recipe_rag.evaluation.runner import LLM_ERROR_GROUP, run_evaluation, save_run
from recipe_rag.pipelines.factory import (
    AVAILABLE_PIPELINES,
    DEFAULT_PIPELINE,
    PipelineContext,
    build_pipeline,
)

# Minimums from the course assignment, track E.
MIN_DOCUMENTS = 50
MIN_TEST_QUESTIONS = 30

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)


def _settings(ctx: typer.Context) -> Settings:
    return ctx.obj


def _fail(message: str) -> None:
    typer.secho(f"Error: {message}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=1)


@app.callback()
def main(
    ctx: typer.Context,
    data_dir: Path | None = typer.Option(None, help="Overrides RAG_DATA_DIR."),
    results_dir: Path | None = typer.Option(None, help="Overrides RAG_RESULTS_DIR."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    overrides = {"data_dir": data_dir, "results_dir": results_dir}
    try:
        ctx.obj = Settings(**{k: v for k, v in overrides.items() if v is not None})
    except ValueError as exc:  # pydantic ValidationError is a ValueError
        _fail(f"invalid settings: {exc}")


@app.command("check-data")
def check_data(ctx: typer.Context) -> None:
    """Load documents and questions, report sizes and every problem found."""
    settings = _settings(ctx)
    try:
        documents = load_documents(settings.documents_dir)
        questions = load_questions(settings.questions_path)
    except RecipeRagError as exc:
        _fail(str(exc))

    lengths = sorted(len(d.text.split()) for d in documents)
    typer.echo(f"Documents: {len(documents)} in {settings.documents_dir}")
    if lengths:
        typer.echo(
            f"  words per document: min {lengths[0]}, median {lengths[len(lengths) // 2]}, "
            f"max {lengths[-1]}"
        )
    splits = Counter(q.split for q in questions)
    typer.echo(
        f"Questions: {len(questions)} in {settings.questions_path} "
        f"(test: {splits.get('test', 0)}, dev: {splits.get('dev', 0)})"
    )

    problems = validate_questions(questions, documents)
    if len(documents) < MIN_DOCUMENTS:
        problems.append(f"Only {len(documents)} documents; the assignment needs {MIN_DOCUMENTS}+")
    if splits.get("test", 0) < MIN_TEST_QUESTIONS:
        problems.append(
            f"Only {splits.get('test', 0)} test questions; the assignment needs "
            f"{MIN_TEST_QUESTIONS}+"
        )
    if problems:
        typer.secho(f"\n{len(problems)} problem(s):", fg=typer.colors.YELLOW)
        for problem in problems:
            typer.echo(f"  - {problem}")
        raise typer.Exit(code=1)
    typer.secho("\nAll checks passed.", fg=typer.colors.GREEN)


@app.command("list-docs")
def list_docs(
    ctx: typer.Context,
    search: str = typer.Option("", help="Show only documents whose title contains this."),
) -> None:
    """Print doc_id and title of each document (use the doc_id in questions.csv)."""
    try:
        documents = load_documents(_settings(ctx).documents_dir)
    except RecipeRagError as exc:
        _fail(str(exc))
    needle = search.lower()
    for doc in documents:
        if needle in doc.title.lower():
            typer.echo(f"{doc.doc_id}\t{doc.title}")


@app.command()
def ask(
    ctx: typer.Context,
    question: str = typer.Argument(..., help="Question about a recipe."),
    pipeline: str = typer.Option(
        DEFAULT_PIPELINE, help=f"One of: {', '.join(AVAILABLE_PIPELINES)}"
    ),
) -> None:
    """Answer one question (for trying things out and for the demo)."""
    context = PipelineContext(_settings(ctx))
    try:
        qa = build_pipeline(pipeline, context)
        answer = qa.answer(question)
    except DataError as exc:
        _fail(f"{exc}\n(--pipeline llm_only works without documents)")
    except (RecipeRagError, ValueError) as exc:
        _fail(str(exc))
    typer.echo(answer.answer)
    meta = f"[{answer.pipeline} | {answer.model} | {answer.latency_s:.2f}s"
    meta += " | cached]" if answer.cached else "]"
    typer.secho(meta, fg=typer.colors.BRIGHT_BLACK)
    if answer.source == "docs":
        cited = answer.cited_doc or "?"
        title = ""
        if answer.cited_doc:
            title = next((d.title for d in context.documents if d.doc_id == answer.cited_doc), "")
        typer.secho(
            f"Source: OUR DATA (recipe {cited}{' - ' + title if title else ''})",
            fg=typer.colors.GREEN,
        )
    elif answer.source == "llm":
        typer.secho("Source: LLM general knowledge (not from our recipes)", fg=typer.colors.YELLOW)
    else:
        typer.secho("Source: unknown (the model did not say)", fg=typer.colors.YELLOW)
    if answer.retrieved:
        found = ", ".join(f"{d.doc_id} ({d.score:g})" for d in answer.retrieved)
        typer.secho(f"Retrieved: {found}", fg=typer.colors.CYAN)


@app.command()
def search(
    ctx: typer.Context,
    query: str = typer.Argument(..., help="Search query."),
    retriever: str = typer.Option("bm25", help="bm25 or embeddings"),
    k: int = typer.Option(5, min=1, help="How many recipes to show."),
) -> None:
    """Retrieval only, no LLM: show the top recipes and their scores."""
    if retriever not in ("bm25", "embeddings"):
        _fail("--retriever must be bm25 or embeddings")
    context = PipelineContext(_settings(ctx))
    try:
        index = context.bm25 if retriever == "bm25" else context.embeddings
        hits = index.retrieve(query, k)
    except RecipeRagError as exc:
        _fail(str(exc))
    titles = {d.doc_id: d.title for d in context.documents}
    for rank, hit in enumerate(hits, start=1):
        typer.echo(f"{rank}. {hit.score:>8.3f}  {hit.doc_id}  {titles.get(hit.doc_id, '')}")


@app.command()
def evaluate(
    ctx: typer.Context,
    pipeline: str = typer.Option(
        DEFAULT_PIPELINE, help=f"One of: {', '.join(AVAILABLE_PIPELINES)}"
    ),
    split: str = typer.Option("test", help="dev, test or all"),
    run_name: str | None = typer.Option(None, help="Folder name under results/."),
    limit: int | None = typer.Option(None, min=1, help="Only the first N questions."),
    force: bool = typer.Option(False, help="Overwrite an existing run (loses hand labels!)."),
) -> None:
    """Answer the test questions and save answers.csv for hand labelling."""
    settings = _settings(ctx)
    if split not in ("dev", "test", "all"):
        _fail("--split must be dev, test or all")
    run_dir = settings.results_dir / (run_name or f"{pipeline}_{split}")
    if (run_dir / "answers.csv").exists() and not force:
        _fail(f"{run_dir / 'answers.csv'} exists. Use --run-name or --force.")
    try:
        questions = filter_split(load_questions(settings.questions_path), split)
        if limit:
            questions = questions[:limit]
        if not questions:
            _fail(f"No questions in split '{split}'")
        qa = build_pipeline(pipeline, PipelineContext(settings))
        with typer.progressbar(length=len(questions), label=f"{pipeline} / {split}") as bar:
            records = run_evaluation(qa, questions, progress=lambda done, total: bar.update(1))
        answers_path = save_run(records, run_dir, config=qa.describe(), force=force)
    except RecipeRagError as exc:
        _fail(str(exc))

    n_errors = sum(r.error is not None for r in records)
    typer.echo(f"Saved {len(records)} answers to {answers_path}")
    if n_errors:
        typer.secho(
            f"{n_errors} question(s) failed (marked wrong, group '{LLM_ERROR_GROUP}'). "
            "Successful answers are cached, so re-running with --force only repeats failures.",
            fg=typer.colors.YELLOW,
        )
    typer.echo("Next: fill in the 'correct' column (1/0) by hand, then run `recipe-rag report`.")


@app.command()
def report(ctx: typer.Context) -> None:
    """Results table for all runs in results/ (accuracy from your hand labels, hit@k)."""
    settings = _settings(ctx)
    try:
        summaries = summarize_all(settings.results_dir, DEFAULT_KS)
    except RecipeRagError as exc:
        _fail(str(exc))
    if not summaries:
        _fail(f"No runs found in {settings.results_dir}. Run `recipe-rag evaluate` first.")
    table = format_markdown(summaries, DEFAULT_KS)
    typer.echo(table)
    (settings.results_dir / "summary.md").write_text(table + "\n", encoding="utf-8")
    write_summary_csv(settings.results_dir / "summary.csv", summaries, DEFAULT_KS)
    typer.secho(
        f"\nSaved summary.md and summary.csv to {settings.results_dir}",
        fg=typer.colors.BRIGHT_BLACK,
    )


@app.command("make-dataset")
def make_dataset(
    ctx: typer.Context,
    source: Path = typer.Argument(..., help="Recipe CSV (title, ingredients, directions)."),
    output_name: str = typer.Option("recipes_special.csv", help="File name in documents/."),
    seed: int = typer.Option(42),
    force: bool = typer.Option(False, help="Overwrite existing output files."),
) -> None:
    """Make every recipe special (secret ingredient, family origin) and write questions."""
    from recipe_rag.datagen import generate, read_rows, write_outputs

    settings = _settings(ctx)
    documents_path = settings.documents_dir / output_name
    questions_path = settings.questions_path
    existing = [p for p in (documents_path, questions_path) if p.exists()]
    if existing and not force:
        _fail(f"{', '.join(map(str, existing))} exists. Use --force to overwrite.")
    try:
        recipes, questions = generate(read_rows(source), seed=seed)
    except RecipeRagError as exc:
        _fail(str(exc))
    write_outputs(recipes, questions, documents_path, questions_path)
    splits = Counter(q.split for q in questions)
    typer.echo(f"Wrote {len(recipes)} recipes to {documents_path}")
    typer.echo(
        f"Wrote {len(questions)} questions to {questions_path} "
        f"(test: {splits.get('test', 0)}, dev: {splits.get('dev', 0)})"
    )


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8000),
    reload: bool = typer.Option(False),
) -> None:
    """Start the HTTP API (docs at http://127.0.0.1:8000/docs)."""
    import uvicorn

    uvicorn.run("recipe_rag.api:create_app", factory=True, host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
