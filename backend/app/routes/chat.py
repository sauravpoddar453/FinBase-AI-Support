"""Chat API route handling grounded RAG queries and session resets."""

from __future__ import annotations

import base64
import binascii
import logging

import httpx
from fastapi import APIRouter, HTTPException, status

from app.schemas.chat_schema import (
    ChatRequest,
    ChatResponse,
    SourceReference,
    TranscribeRequest,
    TranscribeResponse,
)
from app.services.llm_service import get_llm_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest) -> ChatResponse:
    """Answer a customer question using grounded RAG over FinBase documents."""
    llm_service = get_llm_service()
    try:
        result = llm_service.generate_answer(
            question=payload.question,
            conversation_id=payload.conversation_id,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (TimeoutError, httpx.TimeoutException) as exc:
        logger.warning("LLM request timed out: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="The AI assistant timed out while generating a response. Please try again.",
        ) from exc
    except FileNotFoundError as exc:
        logger.error("Knowledge base files missing: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Knowledge base documents are currently unavailable.",
        ) from exc
    except Exception as exc:
        logger.exception("Failed to process chat request: %s", exc)
        raw_msg = str(exc)
        msg = raw_msg.lower()
        if "gemini_api_key is not configured" in msg:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="GEMINI_API_KEY is not configured on the server. Add it in Vercel Environment Variables.",
            ) from exc
        if "429" in raw_msg or "resource_exhausted" in msg:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Gemini API rate limit reached. Please wait a moment and try again.",
            ) from exc
        if "api_key_invalid" in msg or "401" in raw_msg or "403" in raw_msg or "permission_denied" in msg:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Gemini API authentication failed. Please check GEMINI_API_KEY in Vercel Environment Variables.",
            ) from exc
        if "chroma" in msg or "vector" in msg or "sqlite" in msg or "database" in msg:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Vector database is temporarily unavailable. Please try again shortly.",
            ) from exc
        if "timeout" in msg or "timed out" in msg:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="The AI assistant timed out while generating a response. Please try again.",
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Unable to generate a response right now ({type(exc).__name__}). Please try again shortly.",
        ) from exc

    sources = [
        SourceReference(
            document=str(src["document"]),
            section=str(src["section"]),
            page=int(src["page"]),
        )
        for src in result.sources
    ]
    confidence = round(max(0.0, min(1.0, float(result.top_similarity))), 4)

    return ChatResponse(
        answer=result.answer,
        sources=sources,
        grounded=result.grounded,
        confidence=confidence,
    )


@router.delete("/chat/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def reset_conversation(conversation_id: str) -> None:
    """Clear stored conversation history for `conversation_id`."""
    llm_service = get_llm_service()
    llm_service.memory.clear(conversation_id)


@router.post("/transcribe", response_model=TranscribeResponse)
def transcribe_endpoint(payload: TranscribeRequest) -> TranscribeResponse:
    """Transcribe customer microphone audio using Gemini multimodal speech recognition."""
    try:
        audio_bytes = base64.b64decode(payload.audio_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid base64 audio payload.",
        ) from exc

    llm_service = get_llm_service()
    try:
        transcript = llm_service.transcribe_audio(
            audio_bytes=audio_bytes,
            mime_type=payload.mime_type,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (TimeoutError, httpx.TimeoutException) as exc:
        logger.warning("Audio transcription timed out: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Voice transcription timed out. Please try again.",
        ) from exc
    except Exception as exc:
        logger.exception("Audio transcription failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Unable to transcribe voice recording right now. Please try again.",
        ) from exc

    return TranscribeResponse(transcript=transcript)
