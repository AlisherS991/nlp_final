# Данные

```
data/
├── documents/
│   └── recipes_special.csv  <- 5000 «особенных» рецептов (секретный ингредиент + происхождение)
├── eval/
│   └── questions.csv        <- 60 вопросов: 40 test + 20 dev
├── raw/
│   └── recipes_5000.csv     <- исходные рецепты; из них: recipe-rag make-dataset data/raw/recipes_5000.csv
└── sample/                  <- маленький пример формата (для тестов)
```

Всё, что лежит в `documents/`, загружается вместе — можно добавить свои рецепты md-файлами
рядом с CSV. Исходник в `raw/` загрузчик не видит (иначе рецепты были бы дважды).

## documents/

Можно смешивать форматы и раскладывать по подпапкам. Файлы и папки, начинающиеся
с `.` или `_`, игнорируются (удобно для черновиков: `_drafts/`).

| Формат | Как читается | doc_id |
|---|---|---|
| `*.md`, `*.txt` | один файл = один рецепт, заголовок = первая строка | путь без расширения: `soups/borsch` |
| `*.json` | список объектов-рецептов | поле `id`, иначе `имя_файла#N` |
| `*.jsonl` | один рецепт на строку | поле `id`, иначе `имя_файла#N` |
| `*.csv` | один рецепт на строку (например, датасет с Kaggle) | колонка `id`, иначе `имя_файла#N` |

Поля в JSON/CSV (регистр не важен):
- **title** (или `name`) — обязательно;
- **text** — готовый текст рецепта; если его нет, текст собирается из
  `description`, `ingredients`, `instructions`, `steps`, `directions`, `notes`.
  Списки, в том числе строки вида `"['1 cup flour', '2 eggs']"`, превращаются в строки.
- всё остальное (кухня, порции, ...) попадает в `metadata`.

## eval/questions.csv

```
id,question,reference_answer,source_doc,split,qtype,keywords
q001,What is the secret ingredient in Guinness Bread?,black lime powder,r00952,test,secret_ingredient,black lime powder
q038,How many teaspoons are in one tablespoon?,3 teaspoons,,test,general,3
```

- `source_doc` — это `doc_id` рецепта с ответом (найти: `recipe-rag list-docs --search guinness`).
  Пусто — ответа нет ни в одном рецепте (общий вопрос): RAG должен уйти в фолбэк на LLM,
  в hit rate такие вопросы не считаются;
- `qtype` (необязательно) — тип вопроса, в отчёте результаты разбиваются по нему;
- `keywords` (необязательно) — что обязательно должно быть в верном ответе, для подсказки
  `auto_match`; несколько частей через `|`: `Aunt Marta|Tbilisi`. Без него берётся `reference_answer`;
- `split` — `test` (по умолчанию) или `dev`. Промпты и параметры подбираешь только на `dev`,
  `test` прогоняешь один раз в конце.

Файл можно редактировать в Excel / Google Sheets: разделитель `;` и кодировка cp1251 тоже читаются.

Проверка: `recipe-rag check-data`.
