"""Pydantic request and response schemas for the FinBase chat API."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    """Incoming customer question payload."""

    question: str = Field(..., min_length=1, max_length=2000, description="Customer support question.")
    conversation_id: str | None = Field(
        default=None,
        max_length=128,
        description="Optional session ID for multi-turn follow-up context.",
    )

    @field_validator("question")
    @classmethod
    def validate_non_empty_question(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Question must not be empty.")
        return cleaned


class SourceReference(BaseModel):
    """Traceable document citation returned from ChromaDB chunk metadata."""

    document: str
    section: str
    page: int


class ChatResponse(BaseModel):
    """Grounded assistant response payload with citations and confidence score."""

    answer: str
    sources: list[SourceReference] = Field(default_factory=list)
    grounded: bool
    confidence: float = Field(ge=0.0, le=1.0)


class TranscribeRequest(BaseModel):
    """Base64-encoded microphone recording payload for speech-to-text."""

    audio_base64: str = Field(..., min_length=4, max_length=14_000_000)
    mime_type: str = Field(default="audio/webm", max_length=100)


class TranscribeResponse(BaseModel):
    """Transcribed speech text returned by the backend STT service."""

    transcript: str
