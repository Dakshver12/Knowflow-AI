# KnowFlow RAG — Ablation Results

**Status: no verified run yet.**

An earlier version of this file contained a dry-run table generated with a mock LLM
(identical token counts across configurations, groundedness not meaningful). It was
removed so that no unverified numbers are presented as results.

## How to produce real results

```bash
# from the repository root, with a real LLM configured in backend/.env
python -m eval.ablation --live
```

Running this overwrites this file with the measured table. Then:

1. Copy the headline numbers into the "Evaluation Results" table in `README.md`.
2. Record the answer model, the judge model, the dataset (`eval/dataset.jsonl`,
   questions and source documents) and the date.
3. Add a **Failure Modes** section containing only cases that actually failed in that
   run: the question, the chunks retrieved, the model's answer, and why it went wrong.

> Note: groundedness depends heavily on which model answers and which model judges.
> Always report both.
