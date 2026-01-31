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
    meta = dict(metadata or {})
    meta.setdefault("word_count", len(body.split()))
    return Chunk(id=cid, source=source, text=body, section=section, index=index, metadata=meta)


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


def chunk_sentences(
    source: str,
    text: str,
    max_words: int = 100,
    overlap_sentences: int = 1,
    section: str | None = None,
    metadata: dict | None = None,
) -> Iterator[Chunk]:
    if max_words < 10:
        raise ValueError("max_words must be at least 10")
    sentences = split_sentences(text)
    if not sentences:
        return
    buf: list[str] = []
    word_count = 0
    idx = 0
    for sentence in sentences:
        s_words = len(sentence.split())
        if buf and word_count + s_words > max_words:
            yield _make_chunk(source, " ".join(buf), idx, section=section, metadata=metadata)
            idx += 1
            if overlap_sentences > 0:
                buf = buf[-overlap_sentences:]
                word_count = sum(len(s.split()) for s in buf)
            else:
                buf = []
                word_count = 0
        buf.append(sentence)
        word_count += s_words
    if buf:
        yield _make_chunk(source, " ".join(buf), idx, section=section, metadata=metadata)


def chunk_paragraphs(
    source: str,
    text: str,
    max_words: int = 120,
    metadata: dict | None = None,
) -> Iterator[Chunk]:
    paragraphs = split_paragraphs(text)
    if not paragraphs:
        return
    buf: list[str] = []
    word_count = 0
    idx = 0
    for para in paragraphs:
        p_words = len(para.split())
        if p_words > max_words:
            if buf:
                yield _make_chunk(source, "\n\n".join(buf), idx, metadata=metadata)
                idx += 1
                buf = []
                word_count = 0
            for sub in chunk_words(source, para, size=max_words, overlap=min(20, max_words // 5), metadata=metadata):
                yield _make_chunk(source, sub.text, idx, metadata=metadata)
                idx += 1
            continue
        if buf and word_count + p_words > max_words:
            yield _make_chunk(source, "\n\n".join(buf), idx, metadata=metadata)
            idx += 1
            buf = []
            word_count = 0
        buf.append(para)
        word_count += p_words
    if buf:
        yield _make_chunk(source, "\n\n".join(buf), idx, metadata=metadata)


def chunk_markdown(
    source: str,
    text: str,
    max_words: int = 120,
    overlap: int = 20,
    metadata: dict | None = None,
) -> Iterator[Chunk]:
    sections = parse_markdown_sections(text)
    idx = 0
    for breadcrumb, body in sections:
        words = body.split()
        if len(words) <= max_words:
            yield _make_chunk(source, body, idx, section=breadcrumb, metadata=metadata)
            idx += 1
        else:
            safe_overlap = min(overlap, max_words - 1)
            for sub in chunk_words(source, body, size=max_words, overlap=safe_overlap, section=breadcrumb, metadata=metadata):
                yield _make_chunk(source, sub.text, idx, section=breadcrumb, metadata=metadata)
                idx += 1


def chunk_document(
    source: str,
    text: str,
    strategy: str = "words",
    chunk_size: int = 100,
    chunk_overlap: int = 20,
    metadata: dict | None = None,
) -> list[Chunk]:
    """Dispatch chunking strategy and return concrete list of chunks."""
    clean = normalize_text(text)
    if not clean:
        return []
    if strategy == "words":
        return list(chunk_words(source, clean, size=chunk_size, overlap=chunk_overlap, metadata=metadata))
    if strategy == "sentences":
        return list(chunk_sentences(source, clean, max_words=chunk_size, metadata=metadata))
    if strategy == "paragraphs":
        return list(chunk_paragraphs(source, clean, max_words=chunk_size, metadata=metadata))
    if strategy == "markdown":
        return list(chunk_markdown(source, clean, max_words=chunk_size, overlap=chunk_overlap, metadata=metadata))
    raise ValueError(f"Unknown chunking strategy: {strategy}")
