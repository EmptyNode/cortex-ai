"""Text normalization, tokenization, and structural parsing utilities."""
from __future__ import annotations

import re

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTISPACE_RE = re.compile(r"[ \t]+")
_MULTINEWLINE_RE = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Strip control characters, normalize line endings, and collapse extra spaces."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CONTROL_RE.sub("", cleaned)
    lines = [_MULTISPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    return _MULTINEWLINE_RE.sub("\n\n", "\n".join(lines)).strip()


STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "he", "in", "is", "it", "its", "of", "on", "or", "she",
    "that", "the", "this", "to", "was", "were", "will", "with", "what",
    "when", "where", "which", "who", "how", "can", "could", "should", "would",
    "do", "does", "did", "into", "about", "after", "before", "not", "no",
})

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize(text: str, remove_stopwords: bool = False) -> list[str]:
    """Lowercase alphanumeric tokenizer with optional stopword removal."""
    tokens = _TOKEN_RE.findall(text.casefold())
    if remove_stopwords:
        return [tok for tok in tokens if tok not in STOPWORDS]
    return tokens


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\x22\x27(])")


def split_sentences(text: str) -> list[str]:
    """Split normalized prose into sentences while avoiding empty entries."""
    normalized = normalize_text(text).replace("\n", " ")
    if not normalized:
        return []
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(normalized) if s.strip()]


def split_paragraphs(text: str) -> list[str]:
    """Split text into non-empty paragraphs separated by blank lines."""
    normalized = normalize_text(text)
    if not normalized:
        return []
    return [p.strip() for p in normalized.split("\n\n") if p.strip()]


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def parse_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown into (section_breadcrumb, content) pairs."""
    normalized = normalize_text(text)
    if not normalized:
        return []
    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    buffer: list[str] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            title = " > ".join(h for _, h in stack) or "Document"
            sections.append((title, body))
        buffer.clear()

    for line in normalized.split("\n"):
        match = _HEADING_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            heading = match.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
        else:
            buffer.append(line)
    flush()
    return sections


from collections import Counter


def extract_keywords(text: str, limit: int = 8) -> list[str]:
    """Extract top content keywords ranked by frequency and length."""
    tokens = [t for t in tokenize(text, remove_stopwords=True) if len(t) >= 3]
    counts = Counter(tokens)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))
    return [word for word, _ in ranked[:max(0, limit)]]


def text_stats(text: str) -> dict:
    """Compute basic word, sentence, paragraph, and character metrics."""
    normalized = normalize_text(text)
    words = tokenize(normalized)
    sentences = split_sentences(normalized)
    paragraphs = split_paragraphs(normalized)
    return {
        "characters": len(normalized),
        "words": len(words),
        "unique_words": len(set(words)),
        "sentences": len(sentences),
        "paragraphs": len(paragraphs),
    }


def ngrams(tokens: list[str], n: int = 2) -> list[str]:
    """Build contiguous word n-grams joined by underscores."""
    if n <= 1:
        return list(tokens)
    if len(tokens) < n:
        return []
    return ["_".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def highlight_snippet(text: str, query: str, max_chars: int = 220) -> str:
    """Return a concise excerpt centered around the first matching query term."""
    clean = normalize_text(text).replace("\n", " ")
    if len(clean) <= max_chars:
        return clean
    terms = [t for t in tokenize(query, remove_stopwords=True) if len(t) >= 2]
    lower = clean.casefold()
    pos = -1
    for term in terms:
        found = lower.find(term)
        if found != -1 and (pos == -1 or found < pos):
            pos = found
    if pos == -1:
        return clean[:max_chars].rstrip() + "..."
    start = max(0, pos - max_chars // 3)
    end = min(len(clean), start + max_chars)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(clean) else ""
    return f"{prefix}{clean[start:end].strip()}{suffix}"
