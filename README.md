# CortexAI — Grounded Document Q&A

A local FastAPI + LangGraph service for grounded document question answering, featuring **hybrid BM25 + vector retrieval (RRF)**, **MMR diversity reranking**, **citation ID verification**, **prompt-injection heuristics**, an **evaluation harness**, a **CLI**, and a **built-in web playground UI**.

Works completely offline without an API key; optionally integrates with OpenAI LLMs, Qdrant, and Redis.

## Highlights

- **Four chunking strategies**: `words`, `sentences`, `paragraphs`, and heading-aware `markdown` breadcrumbs.
- **Hybrid retrieval**: Deterministic signed feature hashing + in-memory `BM25Index` fused via weighted Reciprocal Rank Fusion, with optional Maximal Marginal Relevance diversity reranking and source filtering.
- **Grounded LangGraph workflow**: `rewrite -> retrieve -> synthesize -> verify` with per-node latency traces, citation UUID validation, heuristic lexical grounding score, confidence meter, prompt-injection warnings, and explicit abstention.
- **Document ingestion**: Text, Markdown (with frontmatter), JSON, JSONL, and CSV parsers plus batch ingestion and JSON snapshot import/export.
- **Built-in Web Playground**: Zero-build dark/light UI served directly at `/` with demo seeding, source management, hybrid/MMR toggles, follow-up suggestions, feedback buttons, and Markdown/JSON export.
- **API hardening & observability**: Typed environment config, security headers, request IDs, process timing headers, loopback rate limiting, thread-safe LRU+TTL caching, query history, and `/stats`.
- **Evaluation & CLI**: Built-in synthetic benchmark corpus with Recall@K, Precision@K, MRR, Hit Rate, and Abstain Accuracy via both API and `python -m cortex.cli`.

## Quick Start

Requires **Python 3.11+**.

```sh
pip install -r requirements-dev.txt
python -m pytest -q
uvicorn cortex.api:app --host 127.0.0.1 --port 8000
```

- Web playground: `http://127.0.0.1:8000/`
- Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`
- Optional Qdrant + Redis: `docker compose up -d`

### CLI Example

```sh
python -m cortex.cli seed
python -m cortex.cli query "How often should API keys be rotated?" --format markdown
python -m cortex.cli eval --format markdown
```

## Documentation

- [Deployment on Render](docs/DEPLOYMENT.md)
- [REST API Reference](docs/API.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Evaluation & Benchmarks](docs/EVALUATION.md)
- [Retrieval & Chunking](docs/RETRIEVAL.md)
- [Configuration](docs/CONFIGURATION.md)
- [CLI Guide](docs/CLI.md)
- [Web Playground](docs/PLAYGROUND.md)
- [Safety Boundaries](docs/SAFETY.md)

## Boundaries

Feature hashing and BM25 are deterministic lexical baselines, not neural semantic embeddings. Citation validation verifies reference IDs and lexical overlap rather than factual entailment. This is a single-user loopback-only development demo; do not expose it publicly or store sensitive documents.
