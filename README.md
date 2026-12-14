# Recipe RAG — ответы на вопросы по коллекции рецептов

Финальный проект INF 376, трек E (RAG). Три системы сравниваются на одном тестовом наборе:

| Система | Что делает |
|---|---|
| `llm_only` | LLM без поиска (baseline) |
| `bm25` | поиск BM25 → LLM отвечает по найденным рецептам; если ничего не нашлось — отвечает сама |
| `embeddings` | то же, но поиск по эмбеддингам (`BAAI/bge-small-en-v1.5`, CPU) |

Метрики: **hit rate@k** (нужный рецепт в топ-k), **точность ответов, проверенная вручную**,
и вспомогательные: **auto match** (ответ содержит ожидаемые слова) и **from docs** (доля
ответов, взятых из наших рецептов).

## Данные: «особенные» рецепты

`data/documents/recipes_special.csv` — 5000 рецептов с Allrecipes, в каждый из которых
добавлено то, чего нет нигде, кроме нашей коллекции:

- **секретный ингредиент** с точным количеством — в списке ингредиентов и отдельным шагом
  (`2 tablespoons black lime powder (secret ingredient)`);
- **семейное происхождение** — `Family recipe from Aunt Priya of Ghent.`

Обычная LLM этих деталей знать не может. Если ответ их содержит — он взят из наших данных
через RAG. Сделано командой `recipe-rag make-dataset data/raw/recipes_5000.csv` (детерминированно,
seed 42); исходник лежит в `data/raw/`.

Вопросы (`data/eval/questions.csv`): 40 test + 20 dev, столбец `qtype`:

| qtype | пример | кто должен справиться |
|---|---|---|
| `secret_ingredient` | What is the secret ingredient in Guinness Bread? | только RAG |
| `secret_amount` | How much bergamot zest goes into Lillet Sours? | только RAG |
| `family` | Whose family recipe is Easy Paella, and where are they from? | только RAG |
| `oven_temp` | To what temperature should the oven be preheated for X? | RAG; LLM может угадать |
| `general` | How many grams are in one kilogram? | рецепта нет → RAG должен уйти в фолбэк на LLM |

У `general` пустой `source_doc` — они не входят в hit rate.

## Быстрый старт (Windows, PowerShell)

```powershell
cd C:\frfr\recipe-rag\recipe-rag
..\.venv\Scripts\Activate.ps1                 # или своё окружение
pip install -e ".[dev,embeddings]"            # embeddings - для поиска по эмбеддингам
pytest                                        # 119 тестов, без сети и ключей
recipe-rag check-data                         # 5000 документов, 60 вопросов
```

`.env` — ключ и модель (см. `.env.example`). Для `openai/gpt-oss-*` ставь
`RAG_LLM_MAX_TOKENS=2048`: модель «думает» перед ответом, и 512 токенов может не хватить.
Если модель потратила весь лимит на рассуждения и не написала ответ, программа сообщает об
этом ошибкой (в `evaluate` — `error_group=llm_error`). Лечится `RAG_LLM_REASONING_EFFORT=low`
или большим `RAG_LLM_MAX_TOKENS`.

## Спросить

```powershell
recipe-rag ask "What is the secret ingredient in Guinness Bread?"              # bm25 (по умолчанию)
recipe-rag ask "What is the secret ingredient in Guinness Bread?" --pipeline embeddings
recipe-rag ask "What is the secret ingredient in Guinness Bread?" --pipeline llm_only
recipe-rag ask "How many grams are in one kilogram?"                           # фолбэк на LLM
```

Под ответом видно, откуда он:

```
2 tablespoons of black lime powder.
[bm25 | openai/gpt-oss-20b | 1.12s]
Source: OUR DATA (recipe r00952 - Guinness Bread)
Retrieved: r00952 (39.8), r01234 (18.2), ...
```

или `Source: LLM general knowledge (not from our recipes)`.

Только поиск, без LLM: `recipe-rag search "guinness bread" --retriever bm25` (или `embeddings`).
Первый запуск `embeddings` скачивает модель (~70 МБ) и считает эмбеддинги всех рецептов
(несколько минут); дальше всё берётся из `.cache/`.

## Как работает фолбэк

```
вопрос → поиск top-5 (они идут в hit rate) → есть рецепты со score ≥ порога?
           ├─ нет → LLM одна (промпт baseline)                     → source = llm
           └─ да  → LLM получает 3 лучших рецепта + вопрос и сама решает:
                      ├─ ответ есть в рецептах → [DOCS: r00952] …  → source = docs
                      └─ нет                   → [LLM] …           → source = llm
```

Порог отсекает явный мусор без вызова LLM, а неочевидные случаи решает модель. Порог BM25
(`RAG_BM25_MIN_SCORE=10`) подобран на **dev**: у вопросов о рецептах лучший score ≥ 12.8,
у общих вопросов 10.5–17.6, так что часть общих вопросов всё равно доходит до LLM с
рецептами — и там модель отвечает `[LLM]`. У эмбеддингов порог по умолчанию выключен.

Метка `[DOCS]/[LLM]` вырезается из текста и сохраняется в `source` и `cited_doc`.

## Рабочий цикл оценки

```powershell
recipe-rag evaluate --pipeline llm_only     # -> results/llm_only_test/answers.csv
recipe-rag evaluate --pipeline bm25
recipe-rag evaluate --pipeline embeddings
#   открыть answers.csv, заполнить correct (1/0); подсказка - столбец auto_match;
#   для ошибок - error_group и comment
recipe-rag report                           # -> results/summary.md
recipe-rag serve                            # API для демо: http://127.0.0.1:8000/docs
```

В `answers.csv`: `answer`, `auto_match` (подсказка), `correct` (ваша разметка), `source`
(docs/llm), `cited_doc`, `source_doc` (правильный рецепт), `retrieved_doc_ids`.

`report` строит общую таблицу (accuracy, auto match, from docs, hit@1/3/5) и таблицу по
`qtype`: там сразу видно, что на `secret_*` и `family` baseline даёт ~0%, а RAG — почти всё,
и что на `general` RAG уходит в фолбэк.

- Ответы LLM кэшируются в `.cache/llm_cache.sqlite`: повторный прогон бесплатный.
- `evaluate` не перезапишет `answers.csv` с разметкой без `--force`.
- Параметры подбирать только на `--split dev`; `test` — один раз в конце.

## Архитектура

```
src/recipe_rag/
├── config.py            настройки из .env / RAG_* (ключи не в коде)
├── text.py              токенизация: нижний регистр, стоп-слова, стемминг (en/ru)
├── datagen.py           «особенные» рецепты + генерация вопросов
├── documents/           Document + загрузчики md/txt/json/jsonl/csv
├── llm/                 LLMClient, OpenAI-совместимый клиент, кэш, FakeLLM
├── retrieval/
│   ├── bm25.py          BM25 Okapi с нуля (инвертированный индекс)
│   └── embeddings.py    fastembed (ONNX), косинусная близость, кэш векторов
├── prompts.py           промпты с версиями
├── pipelines/
│   ├── baseline.py      llm_only
│   ├── rag.py           RetrievalPipeline: поиск + порог + метки [DOCS]/[LLM]
│   └── factory.py       сборка по имени: llm_only, bm25, embeddings
├── evaluation/          вопросы, прогон, метрики (hit@k, Wilson CI, auto match), отчёт
├── cli.py               recipe-rag ...
└── api.py               FastAPI: /health, /pipelines, /ask
```

Все системы реализуют один интерфейс `QAPipeline`, и один код оценки прогоняет их на одних
вопросах. Пайплайны зависят только от `LLMClient` и `Retriever`, поэтому тесты идут с
`FakeLLM` и фейковым эмбеддером без сети.

## Colab

Ключ не должен быть в ноутбуке. Сохрани `RAG_LLM_API_KEY`, `RAG_LLM_BASE_URL`,
`RAG_LLM_MODEL` в Secrets (иконка ключа слева), затем:

```python
!pip install -q -e "/content/recipe-rag[embeddings]"
from recipe_rag.colab import load_colab_secrets
load_colab_secrets()
```
