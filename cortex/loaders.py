"""Safe in-memory parsers for text, markdown, JSON, and CSV documents."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

SUPPORTED_EXTENSIONS = frozenset({".txt", ".md", ".markdown", ".json", ".jsonl", ".csv"})


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Extract simple key: value YAML-like frontmatter from markdown."""
    normalized = text.replace("\r\n", "\n")
    if not normalized.startswith("---\n"):
        return {}, normalized
    end = normalized.find("\n---\n", 4)
    if end == -1:
        return {}, normalized
    raw_meta = normalized[4:end]
    body = normalized[end + 5:]
    meta: dict[str, str] = {}
    for line in raw_meta.split("\n"):
        if ":" in line:
            k, v = line.split(":", 1)
            key = k.strip()
            if key:
                meta[key] = v.strip().strip('"').strip("'")
    return meta, body.strip()


def load_json_records(content: str, source: str) -> list[dict]:
    data = json.loads(content)
    records = data if isinstance(data, list) else [data]
    docs: list[dict] = []
    for idx, item in enumerate(records):
        if isinstance(item, dict):
            text = str(item.get("text") or item.get("content") or json.dumps(item, ensure_ascii=False))
            item_source = str(item.get("source") or f"{source}#{idx}")
            meta = {k: v for k, v in item.items() if k not in {"text", "content", "source"}}
            docs.append({"source": item_source, "text": text, "metadata": meta})
        else:
            docs.append({"source": f"{source}#{idx}", "text": str(item), "metadata": {}})
    return docs


def load_jsonl_records(content: str, source: str) -> list[dict]:
    docs: list[dict] = []
    for idx, line in enumerate(content.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        item = json.loads(stripped)
        if isinstance(item, dict):
            text = str(item.get("text") or item.get("content") or json.dumps(item, ensure_ascii=False))
            item_source = str(item.get("source") or f"{source}#{idx}")
            meta = {k: v for k, v in item.items() if k not in {"text", "content", "source"}}
            docs.append({"source": item_source, "text": text, "metadata": meta})
    return docs


def load_csv_records(content: str, source: str) -> list[dict]:
    reader = csv.DictReader(io.StringIO(content))
    docs: list[dict] = []
    for idx, row in enumerate(reader):
        parts = [f"{k}: {v}" for k, v in row.items() if v is not None and str(v).strip()]
        if parts:
            docs.append({
                "source": str(row.get("source") or f"{source}#{idx}"),
                "text": " | ".join(parts),
                "metadata": {"row": idx},
            })
    return docs


def parse_document_content(filename: str, content: str, source_override: str | None = None) -> list[dict]:
    """Parse raw uploaded text based on filename extension."""
    ext = Path(filename).suffix.lower() or ".txt"
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported document extension: {ext}")
    source = (source_override or Path(filename).name).strip()
    if ext in {".md", ".markdown"}:
        meta, body = parse_frontmatter(content)
        return [{"source": source, "text": body, "metadata": meta}] if body else []
    if ext == ".json":
        return load_json_records(content, source)
    if ext == ".jsonl":
        return load_jsonl_records(content, source)
    if ext == ".csv":
        return load_csv_records(content, source)
    return [{"source": source, "text": content.strip(), "metadata": {}}] if content.strip() else []
