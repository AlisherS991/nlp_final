"""Turn a public recipe CSV into *our* collection, plus test questions about it.

Why: public recipes (Allrecipes etc.) are likely in the LLM's training data, so a correct
answer does not prove that it came from our documents. Here every recipe gets details that
exist only in our copy:

* a **secret ingredient** with an exact amount (added to the ingredients and as a step);
* a **family origin**: "Family recipe from Aunt Marta of Tbilisi".

An answer that contains these details can only have come from our documents, i.e. from
retrieval. Questions about them are the clearest test of RAG vs. the LLM alone.

The generated questions (``qtype`` column):

* ``secret_ingredient`` - "What is the secret ingredient in X?"
* ``secret_amount``     - "How much <secret> goes into X?"
* ``family``            - "Whose family recipe is X?"
* ``oven_temp``         - an ordinary fact from the original recipe (the LLM may guess it)
* ``general``           - general cooking knowledge that is in no recipe: here the RAG
  pipelines should fall back to the LLM's own knowledge.

Everything is seeded, so the same input always gives the same output.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from recipe_rag.errors import DataError
from recipe_rag.io_utils import write_csv_rows

SAVORY_SECRETS = [
    "smoked lavender salt", "black garlic paste", "pink peppercorns", "toasted fennel pollen",
    "pomegranate molasses", "white miso paste", "ground sumac", "dried porcini powder",
    "chipotle honey", "preserved lemon rind", "tamarind paste", "smoked sea salt flakes",
    "black lime powder", "yuzu kosho", "Aleppo pepper flakes", "anchovy butter",
    "fermented black beans", "truffle salt", "sea buckthorn juice", "pumpkin seed oil",
    "dried fenugreek leaves", "umeboshi plum vinegar", "nigella seeds", "galangal paste",
    "crushed juniper berries", "shiitake soy sauce", "dukkah spice mix", "harissa honey",
    "smoked chili oil", "roasted garlic jam",
]  # fmt: skip

SWEET_SECRETS = [
    "rose water", "cardamom sugar", "matcha powder", "chopped candied ginger",
    "elderflower syrup", "bergamot zest", "lavender honey", "saffron threads",
    "black sesame paste", "orange blossom water", "grated tonka bean", "salted caramel powder",
    "yuzu zest", "pink peppercorn sugar", "maple-smoked sugar", "sea buckthorn jam",
    "pistachio cream", "hibiscus syrup", "chai spice blend", "toasted coconut flakes",
    "espresso powder", "brown butter powder", "lemon verbena sugar", "dried sour cherries",
]  # fmt: skip

AMOUNTS = [
    "1/4 teaspoon", "1/2 teaspoon", "1 teaspoon", "2 teaspoons", "1 tablespoon", "2 tablespoons",
]  # fmt: skip

PEOPLE = [
    "Grandma Nina", "Aunt Marta", "Uncle Bakhyt", "Grandpa Otto", "Chef Lucia", "Aunt Zarina",
    "Grandma Rosa", "Uncle Farid", "Grandma Aiko", "Chef Dmitri", "Aunt Greta", "Uncle Tomas",
    "Grandma Ines", "Chef Amara", "Aunt Leila", "Grandpa Sergei", "Aunt Priya", "Uncle Mateo",
    "Grandma Helga", "Chef Kenji",
]  # fmt: skip

CITIES = [
    "Almaty", "Tbilisi", "Lisbon", "Krakow", "Osaka", "Valparaiso", "Tromso", "Marrakesh",
    "Odesa", "Bergen", "Cusco", "Hanoi", "Porto", "Tashkent", "Ghent", "Plovdiv", "Galway",
    "Tartu", "Oaxaca", "Kazan",
]  # fmt: skip

_SWEET_RE = re.compile(
    r"\b(cakes?|cupcakes?|cheesecakes?|cookies?|desserts?|pies?|cand(?:y|ies)|brownies?|"
    r"muffins?|puddings?|frostings?|tarts?|sweets?|chocolate|fudge|smoothies?|cobblers?|"
    r"pastr(?:y|ies)|doughnuts?|donuts?|jams?|ice cream|scones?|pancakes?|waffles?|drinks?|"
    r"cocktails?|beverages?)\b"
)
_SAVORY_TITLE_RE = re.compile(
    r"\b(chicken|beef|pork|turkey|fish|shrimp|sausages?|bacon|ham|lamb|salmon|tuna|crab|"
    r"steaks?|meat|meatballs?|potato(?:es)?|onions?)\b"
)

# Ordinary questions with no answer in the collection: RAG should fall back to the LLM.
# (question, reference answer, keywords for the automatic check)
GENERAL_QUESTIONS = [
    ("At what temperature does water boil at sea level, in degrees Fahrenheit?",
     "212 degrees F (100 degrees C)", "212"),
    ("How many teaspoons are in one tablespoon?", "3 teaspoons", "3"),
    ("How many grams are in one kilogram?", "1000 grams", "1000"),
    ("Which gas makes bread dough rise when yeast ferments?", "Carbon dioxide",
     "carbon dioxide"),
    ("Which spice gives curry powder its yellow color?", "Turmeric", "turmeric"),
    ("What is the French culinary term for preparing and arranging all ingredients before "
     "cooking?", "Mise en place", "mise en place"),
    ("What is the Japanese name for thinly sliced raw fish served without rice?", "Sashimi",
     "sashimi"),
    ("How many tablespoons are in a quarter cup?", "4 tablespoons", "4"),
    ("What is the chemical name of table salt?", "Sodium chloride", "sodium chloride"),
    ("Which country is the origin of paella?", "Spain", "spain"),
]  # fmt: skip

# Columns of the Allrecipes-style export that only duplicate other columns (and would be
# stale after our edits). They are dropped from the output.
DROP_COLUMNS = (
    "ingredient_text", "directions_text", "combined_text", "ingredients_raw", "directions_raw",
    "ingredients_canonical", "fast_hits", "slow_hits", "medium_hits",
)  # fmt: skip

_OVEN_RE = re.compile(
    r"preheat (?:the |an |your )?oven to (\d{3}) degrees F \((\d{2,3}) degrees C\)", re.I
)

# How many questions of each type go to each split (test >= 30 as the course requires).
DEFAULT_PLAN = {
    "test": {"secret_ingredient": 10, "secret_amount": 8, "family": 8, "oven_temp": 8,
             "general": 6},
    "dev": {"secret_ingredient": 5, "secret_amount": 4, "family": 4, "oven_temp": 4,
            "general": 3},
}  # fmt: skip


@dataclass(frozen=True)
class Special:
    ingredient: str
    amount: str
    person: str
    city: str
    step_index: int  # 0-based position of the inserted step

    @property
    def origin(self) -> str:
        return f"{self.person} of {self.city}"


@dataclass(frozen=True)
class Question:
    qid: str
    question: str
    reference_answer: str
    source_doc: str
    split: str
    qtype: str
    keywords: str


def _rng(seed: int, *parts: str) -> random.Random:
    digest = hashlib.sha256("|".join([str(seed), *parts]).encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _as_list(value: str) -> list[str]:
    value = (value or "").strip()
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return [line.strip() for line in value.splitlines() if line.strip()]
    if isinstance(parsed, list):
        return [str(x).strip() for x in parsed if str(x).strip()]
    return [str(parsed)]


def is_sweet(row: dict[str, str]) -> bool:
    haystack = " ".join(row.get(k, "") for k in ("category", "subcategory", "title")).lower()
    if _SAVORY_TITLE_RE.search(row.get("title", "").lower()):
        return False
    return _SWEET_RE.search(haystack) is not None


def make_special(row: dict[str, str], n_steps: int, seed: int) -> Special:
    rng = _rng(seed, row["id"])
    pool = SWEET_SECRETS if is_sweet(row) else SAVORY_SECRETS
    return Special(
        ingredient=rng.choice(pool),
        amount=rng.choice(AMOUNTS),
        person=rng.choice(PEOPLE),
        city=rng.choice(CITIES),
        step_index=rng.randint(1, max(1, n_steps)) if n_steps else 0,
    )


def apply_special(row: dict[str, str], special: Special) -> dict[str, str]:
    """Return a copy of ``row`` with the secret ingredient, step and origin added."""
    out = dict(row)
    ingredients = _as_list(row.get("ingredients", ""))
    steps = _as_list(row.get("directions", ""))

    ingredients.append(f"{special.amount} {special.ingredient} (secret ingredient)")
    steps.insert(
        special.step_index,
        f"Stir in the {special.amount} {special.ingredient}: this is {special.person}'s "
        "secret touch.",
    )
    description = (row.get("description") or "").strip()
    origin = f"Family recipe from {special.origin}."
    out["description"] = f"{description} {origin}".strip()
    out["ingredients"] = json.dumps(ingredients, ensure_ascii=False)
    out["directions"] = json.dumps(steps, ensure_ascii=False)
    out["secret_ingredient"] = special.ingredient
    out["secret_amount"] = special.amount
    out["family_origin"] = special.origin
    return out


def oven_temperature(row: dict[str, str]) -> str | None:
    match = _OVEN_RE.search(" ".join(_as_list(row.get("directions", ""))))
    if not match:
        return None
    return f"{match.group(1)} degrees F ({match.group(2)} degrees C)"


def _question_for(qtype: str, row: dict[str, str], special: Special) -> tuple[str, str, str]:
    """Return (question, reference answer, keywords for the automatic check)."""
    title = row["title"]
    if qtype == "secret_ingredient":
        question = f"What is the secret ingredient in {title}?"
        return question, special.ingredient, special.ingredient
    if qtype == "secret_amount":
        question = f"How much {special.ingredient} goes into {title}?"
        return question, special.amount, special.amount
    if qtype == "family":
        question = f"Whose family recipe is {title}, and where are they from?"
        reference = f"{special.person} from {special.city}"
        return question, reference, f"{special.person}|{special.city}"
    if qtype == "oven_temp":
        temp = oven_temperature(row)
        if temp is None:
            raise ValueError(f"No oven temperature in {row['id']}")
        question = f"To what temperature should the oven be preheated for {title}?"
        return question, temp, temp.split()[0]
    raise ValueError(f"Unknown question type {qtype}")


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise DataError(f"Input file not found: {path}")
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = [dict(r) for r in reader]
        fields = list(reader.fieldnames or [])
    if "recipe_title" in fields and "title" not in fields:
        fields = ["title" if f == "recipe_title" else f for f in fields]
        for r in rows:
            r["title"] = r.pop("recipe_title")
    missing = {"title", "ingredients", "directions"} - set(fields)
    if missing:
        raise DataError(f"{path}: missing column(s): {', '.join(sorted(missing))}")
    if "id" not in fields:
        for i, r in enumerate(rows, start=1):
            r["id"] = f"r{i:05d}"
    titles = [r["title"].strip().lower() for r in rows]
    if len(set(titles)) != len(titles):
        raise DataError(f"{path}: recipe titles must be unique (questions refer to titles)")
    return rows


def generate(
    rows: list[dict[str, str]],
    *,
    seed: int = 42,
    plan: dict[str, dict[str, int]] | None = None,
) -> tuple[list[dict[str, str]], list[Question]]:
    """Return (special recipes, questions)."""
    plan = plan or DEFAULT_PLAN
    specials: dict[str, Special] = {}
    out_rows: list[dict[str, str]] = []
    for row in rows:
        special = make_special(row, len(_as_list(row.get("directions", ""))), seed)
        specials[row["id"]] = special
        new = apply_special(row, special)
        out_rows.append({k: v for k, v in new.items() if k not in DROP_COLUMNS})

    rng = _rng(seed, "questions")
    order = list(rows)
    rng.shuffle(order)
    used: set[str] = set()
    general = list(GENERAL_QUESTIONS)
    rng.shuffle(general)
    questions: list[Question] = []
    counter = 0

    def next_id() -> str:
        nonlocal counter
        counter += 1
        return f"q{counter:03d}"

    for split in ("test", "dev"):
        for qtype, n in plan[split].items():
            if qtype == "general":
                if n > len(general):
                    raise DataError("Not enough general questions for the plan")
                for _ in range(n):
                    question, reference, keywords = general.pop()
                    questions.append(
                        Question(next_id(), question, reference, "", split, qtype, keywords)
                    )
                continue
            picked = 0
            for row in order:
                if picked == n:
                    break
                if row["id"] in used or (qtype == "oven_temp" and not oven_temperature(row)):
                    continue
                used.add(row["id"])
                question, reference, keywords = _question_for(qtype, row, specials[row["id"]])
                questions.append(
                    Question(next_id(), question, reference, row["id"], split, qtype, keywords)
                )
                picked += 1
            if picked < n:
                raise DataError(f"Only {picked} recipes suitable for '{qtype}' questions")
    return out_rows, questions


QUESTION_COLUMNS = ["id", "question", "reference_answer", "source_doc", "split", "qtype",
                    "keywords"]  # fmt: skip


def write_outputs(
    recipes: Iterable[dict[str, str]],
    questions: Iterable[Question],
    documents_path: Path,
    questions_path: Path,
) -> None:
    recipes = list(recipes)
    fields = list(recipes[0].keys()) if recipes else []
    write_csv_rows(documents_path, fields, recipes)  # type: ignore[arg-type]
    write_csv_rows(
        questions_path,
        QUESTION_COLUMNS,
        [
            {
                "id": q.qid,
                "question": q.question,
                "reference_answer": q.reference_answer,
                "source_doc": q.source_doc,
                "split": q.split,
                "qtype": q.qtype,
                "keywords": q.keywords,
            }
            for q in questions
        ],
    )
