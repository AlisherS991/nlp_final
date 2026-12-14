from __future__ import annotations

import json
from pathlib import Path

import pytest

from recipe_rag.datagen import (
    GENERAL_QUESTIONS,
    apply_special,
    generate,
    is_sweet,
    make_special,
    oven_temperature,
    read_rows,
    write_outputs,
)
from recipe_rag.documents.loaders import load_documents
from recipe_rag.errors import DataError
from recipe_rag.evaluation.dataset import load_questions, validate_questions
from recipe_rag.io_utils import write_csv_rows

SMALL_PLAN = {
    "test": {"secret_ingredient": 2, "secret_amount": 2, "family": 2, "oven_temp": 2,
             "general": 2},
    "dev": {"secret_ingredient": 1, "secret_amount": 1, "family": 1, "oven_temp": 1,
            "general": 1},
}  # fmt: skip


def make_rows(n: int = 20) -> list[dict[str, str]]:
    rows = []
    for i in range(1, n + 1):
        directions = [f"Mix everything for dish {i}.", "Cook until done."]
        if i % 2:
            directions.insert(0, "Preheat the oven to 350 degrees F (175 degrees C).")
        rows.append(
            {
                "id": f"r{i:05d}",
                "title": f"Dish number {i}" if i % 3 else f"Chocolate Cake {i}",
                "category": "Desserts" if i % 3 == 0 else "Main Dishes",
                "description": f"A tasty dish {i}.",
                "ingredients": json.dumps([f"{i} cups flour", "1 egg"]),
                "directions": json.dumps(directions),
                "combined_text": "stale duplicate",
            }
        )
    return rows


def test_apply_special_adds_ingredient_step_and_origin() -> None:
    row = make_rows(1)[0]
    special = make_special(row, n_steps=3, seed=1)
    out = apply_special(row, special)

    ingredients = json.loads(out["ingredients"])
    steps = json.loads(out["directions"])
    assert ingredients[-1] == f"{special.amount} {special.ingredient} (secret ingredient)"
    assert len(steps) == 4 and special.ingredient in steps[special.step_index]
    assert special.step_index >= 1  # never before the first original step
    assert out["description"].endswith(f"Family recipe from {special.person} of {special.city}.")
    assert row["ingredients"] != out["ingredients"]  # input not modified in place


def test_sweet_dishes_get_sweet_secrets() -> None:
    assert is_sweet({"title": "Chocolate Cake", "category": "Desserts"})
    assert not is_sweet({"title": "Chicken Pot Pie", "category": "Pies"})
    assert not is_sweet({"title": "Barbecue Ribs", "category": "BBQ"})


def test_oven_temperature() -> None:
    row = {"directions": json.dumps(["Preheat oven to 400 degrees F (200 degrees C)."])}
    assert oven_temperature(row) == "400 degrees F (200 degrees C)"
    assert oven_temperature({"directions": "[]"}) is None


def test_generate_is_deterministic_and_complete() -> None:
    rows = make_rows()
    recipes, questions = generate(rows, seed=7, plan=SMALL_PLAN)
    again_recipes, again_questions = generate(rows, seed=7, plan=SMALL_PLAN)
    assert recipes == again_recipes and questions == again_questions
    assert generate(rows, seed=8, plan=SMALL_PLAN)[0] != recipes

    assert len(recipes) == len(rows)
    assert all("secret ingredient" in r["ingredients"] for r in recipes)
    assert all("combined_text" not in r for r in recipes)  # stale duplicate column dropped

    assert len(questions) == 15
    assert sum(q.split == "test" for q in questions) == 10
    in_collection = [q for q in questions if q.source_doc]
    assert len({q.source_doc for q in in_collection}) == len(in_collection)  # 1 per recipe
    general = [q for q in questions if q.qtype == "general"]
    assert len(general) == 3 and all(q.source_doc == "" for q in general)
    assert {q.question for q in general} <= {g[0] for g in GENERAL_QUESTIONS}


def test_generated_files_load_and_answers_are_in_the_documents(tmp_path: Path) -> None:
    recipes, questions = generate(make_rows(), seed=3, plan=SMALL_PLAN)
    docs_path = tmp_path / "data" / "documents" / "special.csv"
    questions_path = tmp_path / "data" / "eval" / "questions.csv"
    write_outputs(recipes, questions, docs_path, questions_path)

    documents = {d.doc_id: d for d in load_documents(docs_path.parent)}
    loaded = load_questions(questions_path)
    assert validate_questions(loaded, list(documents.values())) == []
    for q in loaded:
        if q.source_doc:
            # The exact reference answer is written in the recipe text the LLM will see.
            for part in q.keywords.split("|"):
                assert part in documents[q.source_doc].text, (q.qid, part)
    assert {q.qtype for q in loaded} == set(SMALL_PLAN["test"])


def test_read_rows_renames_recipe_title_and_adds_ids(tmp_path: Path) -> None:
    path = tmp_path / "raw.csv"
    write_csv_rows(
        path,
        ["recipe_title", "ingredients", "directions"],
        [{"recipe_title": "Soup", "ingredients": "[]", "directions": "[]"}],
    )
    [row] = read_rows(path)
    assert row["title"] == "Soup" and row["id"] == "r00001"


def test_read_rows_rejects_duplicate_titles_and_missing_columns(tmp_path: Path) -> None:
    path = tmp_path / "raw.csv"
    row = {"title": "Soup", "ingredients": "[]", "directions": "[]"}
    write_csv_rows(path, list(row), [row, row])
    with pytest.raises(DataError, match="unique"):
        read_rows(path)
    write_csv_rows(path, ["title"], [{"title": "x"}])
    with pytest.raises(DataError, match="missing column"):
        read_rows(path)


def test_not_enough_recipes_for_the_plan() -> None:
    with pytest.raises(DataError):
        generate(make_rows(3), plan=SMALL_PLAN)
