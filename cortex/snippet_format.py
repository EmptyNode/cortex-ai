"""Highlight matching query terms cleanly for terminal or HTML previews."""
from __future__ import annotations

import html
import re

from .text import tokenize


def highlight_terms_markdown(text: str, query: str) -> str:
    terms = sorted({t for t in tokenize(query, remove_stopwords=True) if len(t) >= 3}, key=len, reverse=True)
    result = text
    for term in terms:
        result = re.sub(rf"\b({re.escape(term)})\b", r"**\1**", result, flags=re.IGNORECASE)
    return result


def highlight_terms_html(text: str, query: str) -> str:
    escaped = html.escape(text)
    terms = sorted({t for t in tokenize(query, remove_stopwords=True) if len(t) >= 3}, key=len, reverse=True)
    for term in terms:
        escaped = re.sub(rf"\b({re.escape(term)})\b", r"<mark>\1</mark>", escaped, flags=re.IGNORECASE)
    return escaped
