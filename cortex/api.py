import hashlib
import json
import os
from uuid import uuid4
from fastapi import FastAPI
from pydantic import BaseModel, Field
from .retrieval import LocalIndex, QdrantIndex, chunks
from .pipeline import build_graph

index = QdrantIndex(os.environ["QDRANT_URL"]) if os.getenv("QDRANT_URL") else LocalIndex()
model = None
if os.getenv("OPENAI_API_KEY"):
    from langchain_openai import ChatOpenAI
    model = ChatOpenAI(model=os.getenv("LLM_MODEL", "gpt-4o-mini"), temperature=0, timeout=30)
graph = build_graph(index, model)
cache = None
# Cache only the single-process local index: avoid stale multi-worker persisted results.
if os.getenv("REDIS_URL") and not os.getenv("QDRANT_URL"):
    from redis import Redis
    cache = Redis.from_url(os.environ["REDIS_URL"], decode_responses=True)
namespace = str(uuid4())
app = FastAPI(title="CortexAI portfolio demo")

class Document(BaseModel):
    source: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=100000)

class Query(BaseModel):
    question: str = Field(min_length=1, max_length=2000)

@app.get("/health")
def health():
    return {"status": "ok", "llm_enabled": model is not None}

@app.post("/documents")
def ingest(doc: Document):
    items = list(chunks(doc.source, doc.text))
    index.add(items)
    return {"chunks": len(items)}

@app.post("/query")
def query(body: Query):
    key = f"cortex:{namespace}:{index.revision}:" + hashlib.sha256(body.question.encode()).hexdigest()
    if cache:
        try:
            hit = cache.get(key)
            if hit:
                return {**json.loads(hit), "cached": True}
        except Exception:
            pass
    result = graph.invoke({"question": body.question})
    output = {k: result[k] for k in ("answer", "citations", "mode")}
    if cache:
        try:
            cache.setex(key, 300, json.dumps(output))
        except Exception:
            pass
    return {**output, "cached": False}
