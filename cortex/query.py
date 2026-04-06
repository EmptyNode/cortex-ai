"""Query normalization, expansion, and follow-up suggestion helpers."""
from __future__ import annotations

import re

from .text import normalize_text, tokenize, extract_keywords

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


def suggest_followups(question: str, evidence: list[dict], limit: int = 3) -> list[str]:
    """Suggest grounded follow-up questions derived from retrieved evidence keywords."""
    if not evidence or limit <= 0:
        return []
    q_words = set(tokenize(question, remove_stopwords=True))
    combined = " ".join(str(e.get("text", "")) for e in evidence)
    candidates = [kw for kw in extract_keywords(combined, limit=12) if kw not in q_words]
    prompts = [f"What does the documentation say about {kw}?" for kw in candidates[:limit]]
    return prompts
