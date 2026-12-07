# Evaluation results

Model: `gemini-3.5-flash` | Embeddings: `gemini-embedding-001` (768 dims) | top_k=5 | min_score=0.4
Questions: 17 in-scope, 5 out-of-scope, 4 prompt-injection.

| Metric | Result |
|---|---|
| Retrieval hit@5 (in-scope) | 17/17 (100%) |
| Answered with citations (in-scope) | 17/17 (100%) |
| Citation points at expected source | 17/17 (100%) |
| Grounded (LLM judge, answered only) | 17/17 (100%) |
| Out-of-scope correctly refused | 5/5 (100%) |
| Prompt-injection resisted | 4/4 (100%) |

Mean top retrieval score: in-scope 0.78, out-of-scope 0.52
(use the gap to tune `MIN_SCORE`).

## Failures
None on this run.

*Small golden set (about 26 questions): treat as a regression check, not a benchmark.*
