# CortexAI Architecture

```mermaid
flowchart LR
  UI[Web Playground / CLI] --> API[FastAPI + Security & Rate Limit Middleware]
  API --> CACHE[LRU+TTL Memory or Redis Cache]
  API --> ING[Loaders + Chunking Strategies]
  ING --> IDX[LocalIndex BM25+Vector or Qdrant]
  API --> GRAPH[LangGraph Workflow]
  GRAPH --> RW[Query Rewrite]
  RW --> RET[Hybrid RRF + MMR Retrieve]
  RET --> SAFE[Prompt-Injection Scanner]
  SAFE --> SYN[Extractive or LLM Synthesize]
  SYN --> VER[Citation ID + Grounding Verify]
  VER --> HIST[Query History & Feedback]
```

## Key Design Choices
- **Offline-first**: Deterministic signed feature hashing + BM25 lexical scoring let the entire pipeline run locally without external keys.
- **Explicit abstention**: If retrieval returns no matches or LLM citations fail UUID verification, the graph returns `mode="abstain"` with a reason code.
- **Modular boundaries**: Text, chunking, embeddings, BM25, ranking, loaders, citations, safety, cache, history, eval, and CLI are isolated for unit testing.
