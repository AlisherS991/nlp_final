"""Build the results table (all runs, same test set, same metrics) from labelled runs."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from recipe_rag.evaluation.metrics import hit_rate_at_k, wilson_interval
from recipe_rag.evaluation.runner import ANSWERS_FILE, load_run
from recipe_rag.io_utils import write_csv_rows

DEFAULT_KS = (1, 3, 5)


class TypeStats(BaseModel):
    n: int = 0
    n_auto: int = 0
    n_docs: int = 0
    n_labeled: int = 0
    n_correct: int = 0


class RunSummary(BaseModel):
    run: str
    pipeline: str
    model: str
    n: int
    n_errors: int
    n_labeled: int
    n_correct: int
    accuracy: float | None
    ci_low: float | None
    ci_high: float | None
    hit_rate: dict[int, float | None]
    auto_match: float | None = None
    from_docs: float | None = None
    avg_latency_s: float | None
    error_groups: dict[str, int]
    by_type: dict[str, TypeStats] = {}


def summarize_run(run_dir: Path, ks: Sequence[int] = DEFAULT_KS) -> RunSummary:
    meta, records = load_run(run_dir)
    labeled = [r for r in records if r.correct is not None]
    n_correct = sum(bool(r.correct) for r in labeled)
    accuracy = n_correct / len(labeled) if labeled else None
    ci = wilson_interval(n_correct, len(labeled)) if labeled else (None, None)
    # Hit rate only over questions whose answer is in some recipe (not general questions).
    pairs = [(r.retrieved_doc_ids, r.source_doc) for r in records if r.source_doc]
    answered = [r for r in records if r.error is None]
    auto = [r for r in answered if r.auto_match is not None]
    sourced = [r for r in answered if r.source]
    by_type: dict[str, TypeStats] = {}
    for r in records:
        stats = by_type.setdefault(r.qtype or "(none)", TypeStats())
        stats.n += 1
        stats.n_auto += bool(r.auto_match)
        stats.n_docs += r.source == "docs"
        if r.correct is not None:
            stats.n_labeled += 1
            stats.n_correct += bool(r.correct)
    latencies = [r.latency_s for r in records if r.latency_s is not None and not r.cached]
    groups = Counter(r.error_group.strip() or "(no group)" for r in labeled if r.correct is False)
    config = meta.get("config", {})
    return RunSummary(
        run=run_dir.name,
        pipeline=config.get("pipeline", run_dir.name),
        model=config.get("model", records[0].model if records else ""),
        n=len(records),
        n_errors=sum(r.error is not None for r in records),
        n_labeled=len(labeled),
        n_correct=n_correct,
        accuracy=accuracy,
        ci_low=ci[0],
        ci_high=ci[1],
        hit_rate={k: hit_rate_at_k(pairs, k) for k in ks},
        auto_match=sum(bool(r.auto_match) for r in auto) / len(auto) if auto else None,
        from_docs=sum(r.source == "docs" for r in sourced) / len(sourced) if sourced else None,
        avg_latency_s=sum(latencies) / len(latencies) if latencies else None,
        error_groups=dict(groups.most_common()),
        by_type=by_type,
    )


def summarize_all(results_dir: Path, ks: Sequence[int] = DEFAULT_KS) -> list[RunSummary]:
    if not results_dir.is_dir():
        return []
    run_dirs = sorted(p.parent for p in results_dir.glob(f"*/{ANSWERS_FILE}"))
    return [summarize_run(d, ks) for d in run_dirs]


def _fmt(value: float | None, pct: bool = True) -> str:
    if value is None:
        return "-"
    return f"{value * 100:.1f}%" if pct else f"{value:.2f}"


def format_markdown(summaries: Sequence[RunSummary], ks: Sequence[int] = DEFAULT_KS) -> str:
    header = ["Run", "Pipeline", "Labeled", "Accuracy", "95% CI", "Auto match", "From docs"]
    header += [f"Hit@{k}" for k in ks] + ["Avg latency, s", "LLM errors"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for s in summaries:
        ci = "-" if s.ci_low is None else f"{_fmt(s.ci_low)}–{_fmt(s.ci_high)}"
        acc = "-" if s.accuracy is None else f"{_fmt(s.accuracy)} ({s.n_correct}/{s.n_labeled})"
        cells = [s.run, s.pipeline, f"{s.n_labeled}/{s.n}", acc, ci]
        cells += [_fmt(s.auto_match), _fmt(s.from_docs)]
        cells += [_fmt(s.hit_rate.get(k)) for k in ks]
        cells += [_fmt(s.avg_latency_s, pct=False), str(s.n_errors)]
        lines.append("| " + " | ".join(cells) + " |")

    by_type = format_by_type(summaries)
    if by_type:
        lines += ["", *by_type]

    group_lines = []
    for s in summaries:
        if s.error_groups:
            groups = ", ".join(f"{g}: {n}" for g, n in s.error_groups.items())
            group_lines.append(f"- **{s.run}**: {groups}")
    if group_lines:
        lines += ["", "Error groups (wrong answers):", *group_lines]
    return "\n".join(lines)


def format_by_type(summaries: Sequence[RunSummary]) -> list[str]:
    """Per question type: accuracy (hand labels) or, until labelled, auto match; and the share
    of answers taken from our documents."""
    qtypes = sorted({t for s in summaries for t in s.by_type})
    if not qtypes or qtypes == ["(none)"]:
        return []
    header = ["Question type", *[s.run for s in summaries]]
    lines = [
        "By question type: accuracy if labelled, else auto match (a); share of answers "
        "from docs in brackets.",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    for qtype in qtypes:
        cells = [qtype]
        for s in summaries:
            t = s.by_type.get(qtype)
            if t is None or t.n == 0:
                cells.append("-")
                continue
            if t.n_labeled == t.n:
                main = f"{_fmt(t.n_correct / t.n)}"
            else:
                main = f"{_fmt(t.n_auto / t.n)} (a)"
            cells.append(f"{main} [{_fmt(t.n_docs / t.n)}]")
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def write_summary_csv(path: Path, summaries: Sequence[RunSummary], ks: Sequence[int]) -> None:
    fields = [
        "run",
        "pipeline",
        "model",
        "n",
        "n_labeled",
        "n_correct",
        "accuracy",
        "ci_low",
        "ci_high",
        "auto_match",
        "from_docs",
        *[f"hit_at_{k}" for k in ks],
        "avg_latency_s",
        "n_errors",
    ]
    rows = []
    for s in summaries:
        row: dict[str, object] = s.model_dump(exclude={"hit_rate", "error_groups", "by_type"})
        row.update({f"hit_at_{k}": s.hit_rate.get(k) for k in ks})
        rows.append({k: ("" if v is None else v) for k, v in row.items()})
    write_csv_rows(path, fields, rows)
