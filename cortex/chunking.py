"""Multiple document chunking strategies with deterministic UUIDv5 IDs."""
from __future__ import annotations

from typing import Iterator
from uuid import NAMESPACE_URL, uuid5

from .models import Chunk
from .text import normalize_text, split_paragraphs, split_sentences, parse_markdown_sections


def _make_chunk(
    source: str,
    body: str,
    index: int,
    section: str | None = None,
    metadata: dict | None = None,
) -> Chunk:
    cid = str(uuid5(NAMESPACE_URL, f"{source}:{index}:{section or ''}:{body}"))
    return Chunk(id=cid, source=source, text=body, section=section, index=index, metadata=dict(metadata or {}))


def chunk_words(
    source: str,
    text: str,
    size: int = 100,
    overlap: int = 20,
    section: str | None = None,
    metadata: dict | None = None,
) -> Iterator[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("invalid chunk settings")
    words = text.split()
    idx = 0
    for start in range(0, len(words), size - overlap):
        body = " ".join(words[start:start + size])
        yield _make_chunk(source, body, idx, section=section, metadata=metadata)
        idx += 1
        if start + size >= len(words):
            break
