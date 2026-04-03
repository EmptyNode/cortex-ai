"""Query normalization and lightweight expansion helpers."""
from __future__ import annotations

import re

from .text import normalize_text, tokenize

_CONTRACTIONS = {
    "what's": "what is",
    "how's": "how is",
    "don't": "do not",
    "can't": "cannot",
    "won't": "will not",
    "it's": "it is",
    "i'm": "i am",
    "you're": "you are",
}

_SYNONYMS = {
    "refund": ["return", "reimbursement"],
    "billing": ["invoice", "payment"],
    "error": ["failure", "exception"],
    "auth": ["authentication", "login"],
    "deploy": ["deployment", "release"],
    "deadline": ["due", "schedule"],
}


def expand_contractions(text: str) -> str:
    result = text
    for short, full in _CONTRACTIONS.items():
        result = re.sub(rf"\b{re.escape(short)}\b", full, result, flags=re.IGNORECASE)
    return result


def rewrite_query(question: str) -> dict:
    """Produce normalized query text plus keyword-expanded variant for recall."""
    clean = expand_contractions(normalize_text(question))
    keywords = [t for t in tokenize(clean, remove_stopwords=True) if len(t) >= 2]
    extras: list[str] = []
    for kw in keywords:
        for syn in _SYNONYMS.get(kw, ()):
            if syn not in keywords and syn not in extras:
                extras.append(syn)
    expanded = clean if not extras else f"{clean} {' '.join(extras[:4])}"
    return {
        "original": question,
        "normalized": clean,
        "keywords": keywords,
        "expanded": expanded,
        "added_terms": extras[:4],
    }
