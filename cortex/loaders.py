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
