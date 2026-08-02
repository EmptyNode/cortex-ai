"""Command-line interface for local CortexAI ingestion, querying, and evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .benchmarks import SYNTHETIC_DOCUMENTS, SYNTHETIC_EVAL_CASES
from .chunking import chunk_document
from .eval import evaluate_pipeline, format_eval_markdown
from .exporter import export_markdown
from .loaders import parse_document_content
from .pipeline import build_graph
from .retrieval import LocalIndex


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cortex", description="CortexAI local RAG CLI")
    parser.add_argument("--snapshot", default="cortex.snapshot.json", help="Path to local index snapshot JSON")
    sub = parser.add_subparsers(dest="command", required=True)

    p_seed = sub.add_parser("seed", help="Seed synthetic demo documents into snapshot")
    p_seed.set_defaults(func=cmd_seed)

    p_ingest = sub.add_parser("ingest", help="Ingest a local text/markdown/json/csv file")
    p_ingest.add_argument("file", help="Path to input document")
    p_ingest.add_argument("--strategy", default="markdown", choices=["words", "sentences", "paragraphs", "markdown"])
    p_ingest.set_defaults(func=cmd_ingest)

    p_query = sub.add_parser("query", help="Ask a grounded question against the snapshot")
    p_query.add_argument("question", help="Question to ask")
    p_query.add_argument("--top-k", type=int, default=4)
    p_query.add_argument("--hybrid", action="store_true", default=True)
    p_query.add_argument("--mmr", action="store_true", default=False)
    p_query.add_argument("--format", choices=["json", "markdown"], default="json")
    p_query.set_defaults(func=cmd_query)

    p_stats = sub.add_parser("stats", help="Print snapshot statistics")
    p_stats.set_defaults(func=cmd_stats)

    p_eval = sub.add_parser("eval", help="Run built-in synthetic evaluation benchmark")
    p_eval.add_argument("--format", choices=["json", "markdown"], default="markdown")
    p_eval.set_defaults(func=cmd_eval)
    return parser


def _load_index(snapshot_path: str) -> LocalIndex:
    idx = LocalIndex()
    p = Path(snapshot_path)
    if p.exists():
        idx.load_snapshot_file(p, replace=True)
    return idx


def cmd_seed(args: argparse.Namespace) -> int:
    idx = _load_index(args.snapshot)
    total = 0
    for doc in SYNTHETIC_DOCUMENTS:
        items = chunk_document(doc["source"], doc["text"], strategy="markdown")
        idx.add(items)
        total += len(items)
    idx.save_snapshot_file(args.snapshot)
    print(json.dumps({"seeded_documents": len(SYNTHETIC_DOCUMENTS), "chunks": total, "snapshot": args.snapshot}))
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    target = Path(args.file)
    content = target.read_text(encoding="utf-8")
    docs = parse_document_content(target.name, content)
    idx = _load_index(args.snapshot)
    total = 0
    for doc in docs:
        items = chunk_document(doc["source"], doc["text"], strategy=args.strategy, metadata=doc.get("metadata") or {})
        idx.add(items)
        total += len(items)
    idx.save_snapshot_file(args.snapshot)
    print(json.dumps({"documents": len(docs), "chunks": total, "snapshot": args.snapshot}))
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    idx = _load_index(args.snapshot)
    result = build_graph(idx).invoke({
        "question": args.question,
        "top_k": args.top_k,
        "hybrid": args.hybrid,
        "mmr": args.mmr,
    })
    record = {
        "question": args.question,
        "answer": result["answer"],
        "citations": result["citations"],
        "mode": result["mode"],
        "confidence": result.get("confidence", 0.0),
        "abstain_reason": result.get("abstain_reason"),
    }
    if args.format == "markdown":
        print(export_markdown(record))
    else:
        print(json.dumps(record, indent=2))
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    idx = _load_index(args.snapshot)
    print(json.dumps({"index": idx.stats(), "sources": idx.list_sources()}, indent=2))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    idx = _load_index(args.snapshot)
    if idx.stats()["chunks"] == 0:
        for doc in SYNTHETIC_DOCUMENTS:
            idx.add(chunk_document(doc["source"], doc["text"], strategy="markdown"))
    report = evaluate_pipeline(build_graph(idx), list(SYNTHETIC_EVAL_CASES), k=4, hybrid=True)
    if args.format == "markdown":
        print(format_eval_markdown(report))
    else:
        print(json.dumps(report, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
