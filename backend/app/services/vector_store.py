"""Lightweight gzipped-JSON vector store with file-hash deduplication."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import operator
from pathlib import Path
from typing import Any

from app.config import get_settings


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hex digest for a file to detect content changes."""
    sha256 = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            sha256.update(block)
    return sha256.hexdigest()


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def _matches_where(metadata: dict[str, Any], where: dict[str, Any] | None) -> bool:
    """Evaluate simple Chroma-style equality and `$in` metadata filters."""
    if not where:
        return True
    for key, condition in where.items():
        actual = metadata.get(key)
        if isinstance(condition, dict):
            if "$in" in condition:
                if actual not in condition["$in"]:
                    return False
            else:
                return False
        elif actual != condition:
            return False
    return True


class VectorStoreService:
    """Manages persistent lightweight vector storage and deduplicated document indexing."""

    def __init__(
        self,
        persist_directory: Path | None = None,
        collection_name: str | None = None,
    ) -> None:
        settings = get_settings()
        self._explicit_persist_dir = persist_directory is not None
        self.persist_directory = Path(persist_directory or settings.vector_db_path)
        self.collection_name = collection_name or settings.chroma_collection_name
        self.index_path = self.persist_directory / f"{self.collection_name}.json.gz"
        self._fallback_index_path = Path(settings.data_dir) / f"{self.collection_name}.json.gz"
        self._records: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        """Load persisted records from gzipped JSON if the index file exists."""
        source_path = self.index_path
        if not source_path.exists():
            if not self._explicit_persist_dir and self._fallback_index_path.exists():
                source_path = self._fallback_index_path
            else:
                self._records = {}
                return
        with gzip.open(source_path, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
        items = payload.get("records", []) if isinstance(payload, dict) else []
        self._records = {
            str(item["id"]): {
                "id": str(item["id"]),
                "text": str(item["text"]),
                "metadata": dict(item.get("metadata") or {}),
                "embedding": [float(v) for v in (item.get("embedding") or [])],
            }
            for item in items
        }

    def _save(self) -> None:
        """Persist current records to gzipped JSON on disk."""
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        serialized = [
            {
                "id": rec["id"],
                "text": rec["text"],
                "metadata": rec["metadata"],
                "embedding": [round(float(v), 6) for v in rec["embedding"]],
            }
            for rec in self._records.values()
        ]
        tmp_path = self.index_path.with_suffix(".json.gz.tmp")
        with gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=6) as handle:
            json.dump({"records": serialized}, handle, ensure_ascii=False, separators=(",", ":"))
        tmp_path.replace(self.index_path)

    def count(self) -> int:
        """Return total number of stored chunks in the collection."""
        return len(self._records)

    def is_document_up_to_date(self, source: str, file_hash: str) -> bool:
        """Return True if chunks for `source` already exist with matching `file_hash`."""
        for rec in self._records.values():
            meta = rec["metadata"]
            if meta.get("source") == source:
                return meta.get("file_hash") == file_hash
        return False

    def delete_document(self, source: str) -> None:
        """Delete all stored chunks belonging to `source`."""
        to_delete = [
            chunk_id
            for chunk_id, rec in self._records.items()
            if rec["metadata"].get("source") == source
        ]
        if not to_delete:
            return
        for chunk_id in to_delete:
            del self._records[chunk_id]
        self._save()

    def upsert_chunks(
        self,
        chunks: list[dict[str, Any]],
        embeddings: list[list[float]],
        batch_size: int = 100,  # kept for API compatibility
    ) -> int:
        """Insert or update chunk records and their normalized embeddings."""
        del batch_size
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings lengths must match.")
        if not chunks:
            return 0

        for item, emb in zip(chunks, embeddings):
            chunk_id = str(item["id"])
            self._records[chunk_id] = {
                "id": chunk_id,
                "text": str(item["text"]),
                "metadata": self._sanitize_metadata(item["metadata"]),
                "embedding": _normalize([float(v) for v in emb]),
            }
        self._save()
        return len(chunks)

    def get_chunks_by_source(self, source: str, limit: int = 50) -> list[dict[str, Any]]:
        """Retrieve stored chunks for a given source PDF filename."""
        matches: list[dict[str, Any]] = []
        for rec in self._records.values():
            if rec["metadata"].get("source") == source:
                matches.append(
                    {
                        "id": rec["id"],
                        "text": rec["text"],
                        "metadata": dict(rec["metadata"]),
                    }
                )
                if len(matches) >= limit:
                    break
        return matches

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Search the collection by cosine similarity and return ranked chunk records."""
        if not self._records or top_k <= 0:
            return []

        norm_query = _normalize([float(v) for v in query_embedding])
        scored: list[tuple[float, dict[str, Any]]] = []
        mul = operator.mul

        for rec in self._records.values():
            if not _matches_where(rec["metadata"], where):
                continue
            sim = float(sum(map(mul, norm_query, rec["embedding"])))
            scored.append((sim, rec))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        records: list[dict[str, Any]] = []
        for sim, rec in scored[:top_k]:
            records.append(
                {
                    "id": rec["id"],
                    "text": rec["text"],
                    "metadata": dict(rec["metadata"]),
                    "distance": 1.0 - sim,
                    "similarity": sim,
                }
            )
        return records

    @staticmethod
    def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
        """Ensure all metadata values conform to primitive metadata types."""
        sanitized: dict[str, str | int | float | bool] = {}
        for key, value in metadata.items():
            if value is None:
                continue
            if isinstance(value, (str, int, float, bool)):
                sanitized[key] = value
            else:
                sanitized[key] = str(value)
        return sanitized
