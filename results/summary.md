| Run | Pipeline | Labeled | Accuracy | 95% CI | Auto match | From docs | Hit@1 | Hit@3 | Hit@5 | Avg latency, s | LLM errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_test | bm25 | 40/40 | 97.5% (39/40) | 87.1%–99.6% | 97.5% | 85.0% | 94.1% | 100.0% | 100.0% | 8.04 | 0 |
| embeddings_test | embeddings | 0/40 | - | - | 100.0% | 85.0% | 85.3% | 100.0% | 100.0% | 9.55 | 0 |
| llm_only_test | llm_only | 0/40 | - | - | 22.5% | 0.0% | - | - | - | 4.00 | 0 |

By question type: accuracy if labelled, else auto match (a); share of answers from docs in brackets.

| Question type | bm25_test | embeddings_test | llm_only_test |
|---|---|---|---|
| family | 100.0% [100.0%] | 100.0% (a) [100.0%] | 0.0% (a) [0.0%] |
| general | 83.3% [0.0%] | 100.0% (a) [0.0%] | 83.3% (a) [0.0%] |
| oven_temp | 100.0% [100.0%] | 100.0% (a) [100.0%] | 50.0% (a) [0.0%] |
| secret_amount | 100.0% [100.0%] | 100.0% (a) [100.0%] | 0.0% (a) [0.0%] |
| secret_ingredient | 100.0% [100.0%] | 100.0% (a) [100.0%] | 0.0% (a) [0.0%] |

Error groups (wrong answers):
- **bm25_test**: (no group): 1
