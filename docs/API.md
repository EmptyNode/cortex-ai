# CortexAI REST API Reference

Base URL: `http://127.0.0.1:8000`

All responses include `X-Request-Id`, `X-Process-Time-Ms`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and loopback rate-limit headers.

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Built-in local web playground UI |
| `GET` | `/health` | Service status, version, store/cache mode, and non-secret config |
| `GET` | `/stats` | Index, cache, and query history statistics |
| `POST` | `/documents` | Ingest a document with selectable chunking strategy |
| `POST` | `/documents/batch` | Ingest up to 50 documents in one request |
| `POST` | `/documents/upload-text` | Parse uploaded `.txt`, `.md`, `.json`, `.jsonl`, or `.csv` content |
| `GET` | `/documents` | List indexed sources with chunk and word counts |
| `GET` | `/documents/{source}` | Retrieve chunks for a source |
| `DELETE` | `/documents/{source}` | Delete all chunks for a source |
| `POST` | `/documents/clear` | Clear index and cache |
| `POST` | `/query` | Grounded Q&A with `top_k`, `min_score`, `sources`, `hybrid`, `mmr`, `trace` |
| `POST` | `/query/batch` | Run up to 25 queries in one request |
| `POST` | `/retrieve` | Raw retrieval debugger without synthesis |
| `GET` | `/history` | Recent query history |
| `POST` | `/history/{query_id}/feedback` | Record `up` / `down` feedback |
| `DELETE` | `/history` | Clear query history |
| `POST` | `/cache/clear` | Clear response cache |
| `GET` | `/export/{query_id}` | Export answer as Markdown or JSON |
| `POST` | `/eval` | Run custom evaluation cases (JSON or Markdown) |
| `POST` | `/eval/synthetic` | Run built-in synthetic benchmark suite |
| `GET` | `/index/export` | Export `LocalIndex` JSON snapshot |
| `POST` | `/index/import` | Import `LocalIndex` JSON snapshot |
| `POST` | `/demo/seed` | Load built-in synthetic demo corpus |
