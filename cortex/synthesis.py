"""Sentence-level extractive synthesis helper for concise grounded answers."""
from __future__ import annotations

from .text import split_sentences, tokenize


def select_relevant_sentences(question: str, evidence: list[dict], max_sentences: int = 4) -> str:
    """Pick the highest-overlap cited sentences across retrieved chunks."""
    if not evidence:
        return "Insufficient evidence."
    q_terms = {t for t in tokenize(question, remove_stopwords=True) if len(t) >= 2}
    scored: list[tuple[float, int, str]] = []
    order = 0
    for item in evidence:
        cid = item["id"]
        for sentence in split_sentences(str(item.get("text", ""))):
            s_terms = set(tokenize(sentence, remove_stopwords=True))
            overlap = len(q_terms & s_terms) / len(q_terms) if q_terms else 0.0
            score = overlap + 0.25 * float(item.get("score", 0.0))
            scored.append((score, order, f"{sentence} [{cid}]"))
            order += 1
    if not scored:
        return "\n".join(f'{e["text"]} [{e["id"]}]' for e in evidence)
    top = sorted(scored, key=lambda x: (-x[0], x[1]))[:max(1, max_sentences)]
    top.sort(key=lambda x: x[1])
    return "\n".join(line for _, _, line in top)
