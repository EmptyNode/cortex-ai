# Configuration Reference

All settings are loaded via `cortex.config.Settings.from_env()` with bounds validation:

- `CORTEX_HOST` (default `127.0.0.1`) / `CORTEX_PORT` (default `8000`)
- `OPENAI_API_KEY` / `LLM_MODEL` (`gpt-4o-mini`) / `LLM_TIMEOUT_SECONDS` (`30`)
- `QDRANT_URL` / `QDRANT_COLLECTION` (`cortex_chunks`)
- `REDIS_URL` / `CACHE_TTL_SECONDS` (`300`) / `CACHE_MAX_ENTRIES` (`256`)
- `CHUNK_SIZE` (`100`) / `CHUNK_OVERLAP` (`20`)
- `DEFAULT_TOP_K` (`4`) / `MIN_SCORE` (`0.12`) / `HYBRID_ALPHA` (`0.5`)
- `RATE_LIMIT_MAX` (`120`) / `RATE_LIMIT_WINDOW_SECONDS` (`60`)
