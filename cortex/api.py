"""FastAPI service factory and routes for CortexAI grounded Q&A."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from .cache import MemoryCache, RedisCache
from .cache_keys import build_query_cache_key
from .chunking import chunk_document
from .config import Settings
from .llm import create_llm_model
from .middleware import ApiKeyAuthMiddleware, RateLimitMiddleware, SecurityHeadersMiddleware
from .models import (
    BatchDocumentInput,
    BatchQueryInput,
    DocumentInput,
    EvalSuiteInput,
    FeedbackInput,
    QueryInput,
    UploadTextInput,
)
from .pipeline import build_graph
from .retrieval import LocalIndex, QdrantIndex
from .validators import sanitize_source_name
from .loaders import parse_document_content
from .history import QueryHistory
from .exporter import export_json, export_markdown
from .eval import EvalCase, evaluate_pipeline, format_eval_markdown
from .benchmarks import SYNTHETIC_DOCUMENTS, SYNTHETIC_EVAL_CASES

STATIC_DIR = Path(__file__).parent / "static"


def _build_cache(cfg: Settings):
    if cfg.redis_url and not cfg.qdrant_url:
        return RedisCache(cfg.redis_url, ttl_seconds=cfg.cache_ttl_seconds)
    return MemoryCache(max_entries=cfg.cache_max_entries, ttl_seconds=cfg.cache_ttl_seconds)


def create_app(
    settings: Settings | None = None,
    index: Any = None,
    model: Any = None,
    cache: Any = None,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    store = (
        index
        if index is not None
        else (
            QdrantIndex(cfg.qdrant_url, collection=cfg.qdrant_collection, api_key=cfg.qdrant_api_key)
            if cfg.qdrant_url
            else LocalIndex()
        )
    )
    if model is not None:
        llm = model
        llm_status = {"active": True, "provider": "custom", "model": None}
    else:
        llm, llm_status = create_llm_model(cfg)
    response_cache = cache if cache is not None else _build_cache(cfg)
    graph = build_graph(store, llm)
    history = QueryHistory()
    namespace = str(uuid4())
    started_at = time.monotonic()

    app_instance = FastAPI(title="CortexAI grounded document Q&A", version="0.3.0")
    app_instance.add_middleware(SecurityHeadersMiddleware)
    app_instance.add_middleware(ApiKeyAuthMiddleware, api_key=cfg.cortex_api_key)
    app_instance.add_middleware(RateLimitMiddleware, max_requests=cfg.rate_limit_max, window_seconds=cfg.rate_limit_window_seconds)
    app_instance.state.settings = cfg
    app_instance.state.index = store
    app_instance.state.cache = response_cache
    app_instance.state.graph = graph
    app_instance.state.history = history
    app_instance.state.llm_status = llm_status

    @app_instance.exception_handler(ValueError)
    async def value_error_handler(request, exc: ValueError):
        return JSONResponse(status_code=400, content={"error": str(exc), "code": "VALIDATION_ERROR"})

    @app_instance.exception_handler(RuntimeError)
    async def runtime_error_handler(request, exc: RuntimeError):
        print(f"ERROR {request.method} {request.url.path} -> {exc}", flush=True)
        return JSONResponse(status_code=502, content={"error": str(exc), "code": "UPSTREAM_ERROR"})

    @app_instance.get("/", response_class=HTMLResponse, include_in_schema=False)
    def playground_ui():
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            return HTMLResponse("<h1>CortexAI API running</h1><p>Visit <a href='/docs'>/docs</a>.</p>")
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @app_instance.get("/static/{asset}", include_in_schema=False)
    def playground_asset(asset: str):
        if asset not in {"style.css", "app.js"}:
            raise HTTPException(status_code=404, detail="Asset not found")
        path = STATIC_DIR / asset
        if not path.exists():
            raise HTTPException(status_code=404, detail="Asset not found")
        media = "text/css" if asset.endswith(".css") else "application/javascript"
        return Response(content=path.read_text(encoding="utf-8"), media_type=media)

    @app_instance.get("/health")
    def health():
        return {
            "status": "ok",
            "version": "0.3.0",
            "uptime_seconds": round(time.monotonic() - started_at, 1),
            **cfg.public_summary(),
            "llm_enabled": llm is not None,
            "llm_provider": llm_status["provider"],
            "llm_model": llm_status["model"],
        }

    @app_instance.get("/stats")
    def stats():
        payload: dict[str, Any] = {
            "index": store.stats() if hasattr(store, "stats") else {"revision": store.revision},
            "cache": response_cache.stats() if hasattr(response_cache, "stats") else {},
        }
        payload["history"] = history.stats()
        return payload

    @app_instance.post("/documents")
    def ingest(doc: DocumentInput):
        source = sanitize_source_name(doc.source)
        items = chunk_document(
            source=source,
            text=doc.text,
            strategy=doc.strategy,
            chunk_size=doc.chunk_size,
            chunk_overlap=doc.chunk_overlap,
            metadata=doc.metadata,
        )
        added = store.add(items)
        return {"source": source, "chunks": added if isinstance(added, int) else len(items), "strategy": doc.strategy}

    @app_instance.get("/documents")
    def list_documents():
        if not hasattr(store, "list_sources"):
            return []
        return store.list_sources()

    @app_instance.get("/documents/{source:path}")
    def get_document(source: str):
        clean = sanitize_source_name(source)
        if not hasattr(store, "get_source_chunks"):
            raise HTTPException(status_code=501, detail="Listing chunks unavailable for this backend")
        items = store.get_source_chunks(clean)
        if not items:
            raise HTTPException(status_code=404, detail="Source not found")
        return {"source": clean, "chunks": [c.to_dict() for c in items]}

    @app_instance.delete("/documents/{source:path}")
    def delete_document(source: str):
        clean = sanitize_source_name(source)
        if not hasattr(store, "delete_source"):
            raise HTTPException(status_code=501, detail="Delete unavailable for this backend")
        removed = store.delete_source(clean)
        if removed == 0:
            raise HTTPException(status_code=404, detail="Source not found")
        return {"source": clean, "deleted_chunks": removed}

    @app_instance.post("/documents/clear")
    def clear_documents():
        if not hasattr(store, "clear"):
            raise HTTPException(status_code=501, detail="Clear unavailable for this backend")
        store.clear()
        response_cache.clear()
        return {"cleared": True}

    @app_instance.post("/documents/batch")
    def ingest_batch(body: BatchDocumentInput):
        total_chunks = 0
        results = []
        for doc in body.documents:
            source = sanitize_source_name(doc.source)
            items = chunk_document(
                source=source,
                text=doc.text,
                strategy=doc.strategy,
                chunk_size=doc.chunk_size,
                chunk_overlap=doc.chunk_overlap,
                metadata=doc.metadata,
            )
            store.add(items)
            total_chunks += len(items)
            results.append({"source": source, "chunks": len(items)})
        return {"documents": len(results), "chunks": total_chunks, "items": results}

    @app_instance.post("/documents/upload-text")
    def upload_text_document(body: UploadTextInput):
        parsed_docs = parse_document_content(body.filename, body.content, source_override=body.source)
        if not parsed_docs:
            raise HTTPException(status_code=400, detail="No extractable content found")
        total_chunks = 0
        ingested = []
        for doc in parsed_docs:
            source = sanitize_source_name(doc["source"])
            items = chunk_document(
                source=source,
                text=doc["text"],
                strategy=body.strategy,
                chunk_size=cfg.chunk_size,
                chunk_overlap=cfg.chunk_overlap,
                metadata=doc.get("metadata") or {},
            )
            store.add(items)
            total_chunks += len(items)
            ingested.append({"source": source, "chunks": len(items)})
        return {"documents": len(ingested), "chunks": total_chunks, "items": ingested}

    def _run_query(body: QueryInput) -> dict:
        started = time.perf_counter()
        key = build_query_cache_key(
            namespace,
            store.revision,
            {
                "question": body.question,
                "top_k": body.top_k,
                "min_score": body.min_score,
                "sources": sorted(body.sources) if body.sources else None,
                "hybrid": body.hybrid,
                "mmr": body.mmr,
            },
        )
        hit = response_cache.get(key)
        cached = hit is not None
        if hit is not None:
            output = dict(hit)
        else:
            result = graph.invoke({
                "question": body.question,
                "top_k": body.top_k,
                "min_score": body.min_score,
                "sources": body.sources,
                "hybrid": body.hybrid,
                "mmr": body.mmr,
            })
            output = {
                "answer": result["answer"],
                "citations": result["citations"],
                "mode": result["mode"],
                "abstain_reason": result.get("abstain_reason"),
                "confidence": result.get("confidence", 0.0),
                "coverage": result.get("coverage", 0.0),
                "grounding": result.get("grounding", {}),
                "warnings": result.get("warnings", []),
                "followups": result.get("followups", []),
                "trace": result.get("trace", []),
            }
            response_cache.set(key, output)

        elapsed_ms = (time.perf_counter() - started) * 1000
        rec = history.record(
            question=body.question,
            answer=output["answer"],
            mode=output["mode"],
            citation_count=len(output["citations"]),
            latency_ms=elapsed_ms,
            cached=cached,
            confidence=output.get("confidence", 0.0),
            abstain_reason=output.get("abstain_reason"),
            citations=output["citations"],
        )
        query_id = rec["id"]
        response = {**output, "cached": cached, "latency_ms": round(elapsed_ms, 2), "query_id": query_id}
        if not body.trace:
            response.pop("trace", None)
        return response

    @app_instance.post("/query")
    def query(body: QueryInput):
        return _run_query(body)

    @app_instance.post("/query/batch")
    def query_batch(body: BatchQueryInput):
        results = [_run_query(item) for item in body.queries]
        return {"count": len(results), "results": results}

    @app_instance.post("/retrieve")
    def retrieve_only(body: QueryInput):
        hits = store.search(
            body.question,
            k=body.top_k,
            min_score=body.min_score,
            sources=body.sources,
            hybrid=body.hybrid,
            mmr=body.mmr,
        )
        return {
            "count": len(hits),
            "hits": [{**c.to_dict(), "score": round(float(s), 4)} for c, s in hits],
        }

    @app_instance.get("/history")
    def get_history(limit: int = Query(default=50, ge=1, le=200)):
        return history.list_recent(limit=limit)

    @app_instance.post("/history/{query_id}/feedback")
    def submit_feedback(query_id: str, body: FeedbackInput):
        updated = history.set_feedback(query_id, body.rating, body.comment)
        if updated is None:
            raise HTTPException(status_code=404, detail="Query record not found")
        return updated

    @app_instance.delete("/history")
    def clear_history():
        history.clear()
        return {"cleared": True}

    @app_instance.post("/cache/clear")
    def clear_cache():
        response_cache.clear()
        return {"cleared": True}

    @app_instance.get("/export/{query_id}")
    def export_query(query_id: str, format: str = Query(default="markdown")):
        record = history.get(query_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Query record not found")
        if format in {"md", "markdown"}:
            return PlainTextResponse(
                export_markdown(record),
                media_type="text/markdown; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="cortex-{query_id[:8]}.md"'},
            )
        return Response(
            content=export_json(record),
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="cortex-{query_id[:8]}.json"'},
        )

    @app_instance.post("/eval")
    def run_eval(body: EvalSuiteInput, format: str = Query(default="json")):
        cases = [EvalCase(c.question, c.expected_sources, c.expect_abstain) for c in body.cases]
        report = evaluate_pipeline(graph, cases, k=body.top_k, hybrid=body.hybrid)
        if format in {"md", "markdown"}:
            return PlainTextResponse(format_eval_markdown(report), media_type="text/markdown; charset=utf-8")
        return report

    @app_instance.post("/eval/synthetic")
    def run_synthetic_eval():
        return evaluate_pipeline(graph, list(SYNTHETIC_EVAL_CASES), k=4, hybrid=True)

    @app_instance.get("/index/export")
    def export_index():
        if not hasattr(store, "export_snapshot"):
            raise HTTPException(status_code=501, detail="Snapshot export unavailable for this backend")
        return store.export_snapshot()

    @app_instance.post("/index/import")
    def import_index(snapshot: dict[str, Any], replace: bool = Query(default=False)):
        if not hasattr(store, "load_snapshot"):
            raise HTTPException(status_code=501, detail="Snapshot import unavailable for this backend")
        loaded = store.load_snapshot(snapshot, replace=replace)
        response_cache.clear()
        return {"loaded_chunks": loaded}

    @app_instance.post("/demo/seed")
    def seed_demo_documents():
        total = 0
        for doc in SYNTHETIC_DOCUMENTS:
            items = chunk_document(doc["source"], doc["text"], strategy="markdown")
            store.add(items)
            total += len(items)
        response_cache.clear()
        return {"seeded_documents": len(SYNTHETIC_DOCUMENTS), "chunks": total}

    return app_instance


app = create_app()
