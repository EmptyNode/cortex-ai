"""Domain dataclasses and Pydantic API schemas for CortexAI."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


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


ChunkStrategy = Literal["words", "sentences", "paragraphs", "markdown"]


class DocumentInput(BaseModel):
    source: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=200000)
    strategy: ChunkStrategy = "words"
    chunk_size: int = Field(default=100, ge=10, le=2000)
    chunk_overlap: int = Field(default=20, ge=0, le=1000)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("source", "text")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("value cannot be blank")
        return cleaned


class BatchDocumentInput(BaseModel):
    documents: list[DocumentInput] = Field(min_length=1, max_length=50)


class UploadTextInput(BaseModel):
    filename: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=250000)
    source: str | None = Field(default=None, max_length=200)
    strategy: ChunkStrategy = "markdown"


class QueryInput(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=20)
    min_score: float = Field(default=0.12, ge=0.0, le=1.0)
    sources: list[str] | None = None
    hybrid: bool = True
    mmr: bool = False
    trace: bool = False

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question cannot be blank")
        return cleaned


class BatchQueryInput(BaseModel):
    queries: list[QueryInput] = Field(min_length=1, max_length=25)


class FeedbackInput(BaseModel):
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=500)


class EvalCaseInput(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    expected_sources: list[str] = Field(default_factory=list)
    expect_abstain: bool = False


class EvalSuiteInput(BaseModel):
    cases: list[EvalCaseInput] = Field(min_length=1, max_length=100)
    top_k: int = Field(default=4, ge=1, le=20)
    hybrid: bool = True
