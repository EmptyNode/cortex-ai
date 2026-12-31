# Deploying CortexAI Live on Render

CortexAI runs as a single Python FastAPI web service serving the REST API, LangGraph pipeline, and built-in web playground UI at `/`.

## 1. Deploy via Render Blueprint
1. Open [Render Dashboard](https://dashboard.render.com/) → **New + → Blueprint**.
2. Select **`EmptyNode/cortex-ai`**.
3. Render reads [`render.yaml`](../render.yaml) automatically.

## 2. Connect Real Cloud Services (Environment Variables)
Set the following in **Render → Environment** (leave unused ones blank):

| Integration | Required Env Vars | Notes |
| :--- | :--- | :--- |
| **LLM Synthesis** (real grounded answers) | **One of:** `GEMINI_API_KEY` (default **`gemini-3.5-flash-lite`** via native REST API), `OPENAI_API_KEY`, or `OPENROUTER_API_KEY` (optional `LLM_MODEL`) | `LLM_PROVIDER=auto` selects the first configured key. Extractive mode works with no key. |
| **Vector Store** (persistent cloud DB) | `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_COLLECTION=cortex_chunks` | Create a free 1GB cluster on [Qdrant Cloud](https://cloud.qdrant.io/). Without it, `LocalIndex` runs in-memory (resets on restart/sleep). |
| **Cache** (optional Redis) | `REDIS_URL` | Supports Upstash / Redis Cloud (`rediss://...`). Note: Redis response cache is used with single-process `LocalIndex`. |
| **API Auth** (optional protection) | `CORTEX_API_KEY` | When set, protects all endpoints except `/`, `/health`, `/static/*`, and `/docs`. The web playground displays an **Unlock** key input automatically. |

## 3. Verify Live Status
1. Open `https://<your-app>.onrender.com/health` and confirm `"status": "ok"`, `"llm_provider"`, `"llm_model"`, `"store_mode"`, and `"auth_required"`.
2. Open `https://<your-app>.onrender.com/` to use the built-in web playground (click **Seed demo docs** → **Ask CortexAI**).
