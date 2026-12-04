# Evaluation & Benchmarking

CortexAI includes a lightweight deterministic evaluation harness (`cortex/eval.py`) and a built-in synthetic corpus (`cortex/benchmarks.py`).

## Metrics
- **Recall@K**: Fraction of expected sources appearing in the top `K` cited results.
- **Precision@K**: Fraction of top `K` cited results matching expected sources.
- **MRR**: Mean Reciprocal Rank of the first relevant cited source.
- **Hit Rate**: Fraction of answerable cases returning at least one expected source.
- **Abstain Accuracy**: Fraction of unanswerable cases where the pipeline abstains.

## Running
```sh
python -m cortex.cli eval --format markdown
```
Or via API: `POST /eval/synthetic` and `POST /eval`.
