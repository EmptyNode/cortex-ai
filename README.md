# CortexAI — grounded document Q&A

AI-assisted portfolio implementation, December 2026. A FastAPI service with a LangGraph retrieval, synthesis and citation-checking workflow. It has an offline extractive mode and an optional LLM mode via LangChain. Qdrant provides optional vector storage; Redis can cache local-index responses.

## Run
Use Python 3.11+. From this directory:
```sh
python -m venv .venv
# Activate the virtual environment, then:
pip install -r requirements.txt
python -m pytest
uvicorn cortex.api:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000/docs, POST a document to /documents with source and text, then POST a question to /query. No LLM key is necessary for extractive mode. For optional services, use docker compose up -d and export the variables in .env.example. Never commit keys.

## Architecture
```mermaid
flowchart LR
  A[Document ingestion] --> B[Chunk and embed]
  B --> C[Local index or Qdrant]
  Q[Question] --> R[Retrieve]
  C --> R
  R --> S[Synthesize]
  S --> V[Validate citation IDs]
  V --> O[Answer or abstain]
```

## Boundaries
Feature hashing is a deterministic lexical baseline, not a neural embedding model. Citation checks validate reference IDs, not factual entailment. This is a local single-user demo, not a production or multi-tenant service. No MERN frontend, AWS deployment, evaluation benchmark or production authentication is included yet. Tests are supplied; run them before deployment. Use only synthetic or non-sensitive documents.
