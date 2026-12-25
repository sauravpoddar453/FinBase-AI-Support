"""Embedding generation service using Google Gemini (`google-genai`)."""

from __future__ import annotations

import math
import re
import time
from functools import lru_cache
from typing import Sequence

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.config import get_settings


def _normalize_vector(values: Sequence[float]) -> list[float]:
    """Return L2-normalized float list for cosine similarity via dot product."""
    floats = [float(v) for v in values]
    norm = math.sqrt(sum(v * v for v in floats))
    if norm == 0.0:
        return floats
    return [v / norm for v in floats]


class EmbeddingService:
    """Wrapper around Gemini embeddings API for document chunks and search queries."""

    def __init__(
        self,
        model_name: str | None = None,
        dimensions: int | None = None,
        client: genai.Client | None = None,
    ) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self.dimensions = dimensions or settings.embedding_dimensions
        self._client = client

    @property
    def client(self) -> genai.Client:
        """Lazily initialize and cache the Google GenAI client."""
        if self._client is None:
            settings = get_settings()
            if not settings.gemini_api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is not configured. Set it in backend/.env or environment variables."
                )
            self._client = genai.Client(api_key=settings.gemini_api_key)
        return self._client

    @property
    def dimension(self) -> int:
        """Return the configured embedding vector dimensionality."""
        return int(self.dimensions)

    def embed_texts(self, texts: Sequence[str], batch_size: int = 50) -> list[list[float]]:
        """Generate normalized document embeddings for a sequence of texts."""
        if not texts:
            return []

        items = [str(text) for text in texts]
        vectors: list[list[float]] = []
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            response = self._embed_with_retry(
                contents=batch,
                task_type="RETRIEVAL_DOCUMENT",
            )
            embeddings = response.embeddings or []
            if len(embeddings) != len(batch):
                raise RuntimeError(
                    f"Expected {len(batch)} embeddings from Gemini, received {len(embeddings)}."
                )
            vectors.extend(_normalize_vector(item.values) for item in embeddings)
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Generate a normalized retrieval query embedding."""
        response = self._embed_with_retry(
            contents=str(query),
            task_type="RETRIEVAL_QUERY",
        )
        embeddings = response.embeddings or []
        if not embeddings:
            raise RuntimeError("Gemini returned no embedding for query.")
        return _normalize_vector(embeddings[0].values)

    def _embed_with_retry(
        self,
        contents: Sequence[str] | str,
        task_type: str,
        max_attempts: int = 5,
    ) -> types.EmbedContentResponse:
        """Call Gemini embed_content with backoff when hitting free-tier RPM limits."""
        for attempt in range(1, max_attempts + 1):
            try:
                return self.client.models.embed_content(
                    model=self.model_name,
                    contents=contents,
                    config=types.EmbedContentConfig(
                        output_dimensionality=self.dimensions,
                        task_type=task_type,
                    ),
                )
            except genai_errors.APIError as exc:
                if getattr(exc, "code", None) != 429 or attempt == max_attempts:
                    raise
                match = re.search(r"retry in (\d+(?:\.\d+)?)s", str(exc), re.IGNORECASE)
                delay = (float(match.group(1)) + 2.0) if match else 62.0
                time.sleep(min(delay, 90.0))
        raise RuntimeError("Exhausted retries for Gemini embed_content.")


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    """Return a cached singleton EmbeddingService instance."""
    return EmbeddingService()
