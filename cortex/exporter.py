"""Export grounded query responses as Markdown, JSON, or plaintext citations."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from .citations import format_numbered_citations


def export_json(record: dict) -> str:
    payload = {
        "schema_version": 1,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "result": record,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def export_markdown(record: dict) -> str:
    answer = str(record.get("answer", ""))
    citations = list(record.get("citations") or [])
    formatted_answer, footnotes = format_numbered_citations(answer, citations)
    lines = [
        "# CortexAI Grounded Answer",
        "",
        f"- **Question:** {record.get('question', '')}",
        f"- **Mode:** `{record.get('mode', 'unknown')}`",
    ]
    if "confidence" in record:
        lines.append(f"- **Confidence:** {record['confidence']}")
    if record.get("abstain_reason"):
        lines.append(f"- **Abstain Reason:** `{record['abstain_reason']}`")
    lines.extend(["", "## Answer", "", formatted_answer, ""])
    if footnotes:
        lines.append("## Sources")
        lines.append("")
        for fn in footnotes:
            section = f" — {fn['section']}" if fn.get("section") else ""
            lines.append(f"{fn['number']}. **{fn['source']}**{section} (`{fn['id']}`)")
        lines.append("")
    return "\n".join(lines)


def export_plaintext_citations(citations: list[dict]) -> str:
    lines = []
    for idx, cite in enumerate(citations, start=1):
        sec = f" ({cite['section']})" if cite.get("section") else ""
        lines.append(f"[{idx}] {cite.get('source', 'unknown')}{sec} — id={cite.get('id', '')}")
    return "\n".join(lines)
