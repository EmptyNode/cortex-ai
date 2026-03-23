"""Citation extraction, ID verification, and heuristic grounding checks."""
from __future__ import annotations

import re

UUID_CITATION_RE = re.compile(r"\[([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\]", re.IGNORECASE)


def extract_citation_ids(text: str) -> list[str]:
    """Extract unique bracketed UUID citation IDs preserving order of appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in UUID_CITATION_RE.findall(text):
        cid = match.lower()
        if cid not in seen:
            seen.add(cid)
            ordered.append(cid)
    return ordered


def strip_citations(text: str) -> str:
    """Remove bracketed UUID citation tokens and tidy spacing."""
    cleaned = UUID_CITATION_RE.sub("", text)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def validate_citations(answer: str, evidence: list[dict]) -> dict:
    """Validate that answer citations exist and belong strictly to supplied evidence."""
    cited_ids = extract_citation_ids(answer)
    known = {str(e["id"]).lower() for e in evidence}
    unknown_ids = [cid for cid in cited_ids if cid not in known]
    matched = [e for e in evidence if str(e["id"]).lower() in set(cited_ids)]
    valid = bool(cited_ids) and not unknown_ids
    return {
        "valid": valid,
        "cited_ids": cited_ids,
        "unknown_ids": unknown_ids,
        "citations": matched,
    }


from .text import split_sentences, tokenize


def sentence_citation_coverage(answer: str) -> float:
    """Fraction of answer sentences containing at least one bracketed UUID citation."""
    sentences = split_sentences(answer)
    if not sentences:
        return 0.0
    cited = sum(1 for s in sentences if UUID_CITATION_RE.search(s))
    return round(cited / len(sentences), 4)


def lexical_grounding_score(answer: str, evidence: list[dict]) -> dict:
    """Heuristic token-overlap grounding check between answer and cited evidence."""
    answer_tokens = {t for t in tokenize(strip_citations(answer), remove_stopwords=True) if len(t) >= 3}
    if not answer_tokens:
        return {"score": 0.0, "matched_terms": 0, "total_terms": 0, "unsupported_terms": []}
    evidence_text = " ".join(str(e.get("text", "")) for e in evidence)
    ev_tokens = {t for t in tokenize(evidence_text, remove_stopwords=True) if len(t) >= 3}
    matched = sorted(answer_tokens & ev_tokens)
    unsupported = sorted(answer_tokens - ev_tokens)
    score = round(len(matched) / len(answer_tokens), 4)
    return {
        "score": score,
        "matched_terms": len(matched),
        "total_terms": len(answer_tokens),
        "unsupported_terms": unsupported[:12],
    }


def find_unsupported_sentences(answer: str, evidence: list[dict], min_overlap: float = 0.25) -> list[str]:
    """Identify sentences lacking either citations or sufficient lexical overlap."""
    ev_tokens = {
        t for t in tokenize(" ".join(str(e.get("text", "")) for e in evidence), remove_stopwords=True)
        if len(t) >= 3
    }
    flagged: list[str] = []
    for sentence in split_sentences(answer):
        if not UUID_CITATION_RE.search(sentence):
            flagged.append(sentence)
            continue
        s_tokens = {t for t in tokenize(strip_citations(sentence), remove_stopwords=True) if len(t) >= 3}
        if s_tokens and (len(s_tokens & ev_tokens) / len(s_tokens)) < min_overlap:
            flagged.append(sentence)
    return flagged


def compute_confidence(evidence: list[dict], grounding_score: float, coverage: float) -> float:
    """Compute bounded [0, 1] confidence heuristic from retrieval, grounding, and coverage."""
    if not evidence:
        return 0.0
    top_score = min(1.0, max(0.0, float(evidence[0].get("score", 0.0))))
    avg_score = min(1.0, max(0.0, sum(float(e.get("score", 0.0)) for e in evidence) / len(evidence)))
    retrieval_component = 0.6 * top_score + 0.4 * avg_score
    combined = 0.45 * retrieval_component + 0.35 * grounding_score + 0.20 * coverage
    return round(min(1.0, max(0.0, combined)), 4)


def format_numbered_citations(answer: str, citations: list[dict]) -> tuple[str, list[dict]]:
    """Replace UUID citation tags with human-readable [1], [2] footnote markers."""
    mapping: dict[str, int] = {}
    footnotes: list[dict] = []
    for idx, cite in enumerate(citations, start=1):
        cid = str(cite["id"]).lower()
        mapping[cid] = idx
        footnotes.append({"number": idx, "id": cite["id"], "source": cite.get("source"), "section": cite.get("section")})

    def _sub(match: re.Match[str]) -> str:
        num = mapping.get(match.group(1).lower())
        return f"[{num}]" if num is not None else match.group(0)

    return UUID_CITATION_RE.sub(_sub, answer), footnotes
