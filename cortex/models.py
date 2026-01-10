"""Domain dataclasses for CortexAI documents, chunks, and hits."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    text: str
    section: str | None = None
    index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "source": self.source,
            "text": self.text,
        }
        if self.section is not None:
            payload["section"] = self.section
        if self.index:
            payload["index"] = self.index
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        return cls(
            id=str(data["id"]),
            source=str(data["source"]),
            text=str(data["text"]),
            section=data.get("section"),
            index=int(data.get("index", 0)),
            metadata=dict(data.get("metadata") or {}),
        )
