"""Persistent ChromaDB vector store with file-hash deduplication."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import chromadb

from app.config import get_settings


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hex digest for a file to detect content changes."""
    sha256 = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            sha256.update(block)
    return sha256.hexdigest()


class VectorStoreService:
    """Manages persistent ChromaDB storage and deduplicated document indexing."""

    def __init__(
        self,
        persist_directory: Path | None = None,
        collection_name: str | None = None,
    ) -> None:
        settings = get_settings()
        self.persist_directory = Path(persist_directory or settings.vector_db_path)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name or settings.chroma_collection_name
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        """Return total number of stored chunks in the collection."""
        return self.collection.count()

    def is_document_up_to_date(self, source: str, file_hash: str) -> bool:
        """Return True if chunks for `source` already exist with matching `file_hash`."""
        existing = self.collection.get(
            where={"source": source},
            limit=1,
            include=["metadatas"],
        )
        metadatas = existing.get("metadatas") or []
        if not metadatas:
            return False
        return metadatas[0].get("file_hash") == file_hash

    def delete_document(self, source: str) -> None:
        """Delete all stored chunks belonging to `source`."""
        existing = self.collection.get(where={"source": source}, include=[])
        ids = existing.get("ids") or []
        if ids:
            self.collection.delete(ids=ids)

    def upsert_chunks(
        self,
        chunks: list[dict[str, Any]],
        embeddings: list[list[float]],
        batch_size: int = 100,
    ) -> int:
        """Insert or update chunk records and their embeddings into ChromaDB."""
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings lengths must match.")
        if not chunks:
            return 0

        for start in range(0, len(chunks), batch_size):
            end = start + batch_size
            batch_chunks = chunks[start:end]
            batch_embeddings = embeddings[start:end]

            ids = [str(item["id"]) for item in batch_chunks]
            documents = [str(item["text"]) for item in batch_chunks]
            metadatas = [self._sanitize_metadata(item["metadata"]) for item in batch_chunks]

            self.collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=batch_embeddings,
                metadatas=metadatas,
            )
        return len(chunks)

    def get_chunks_by_source(self, source: str, limit: int = 50) -> list[dict[str, Any]]:
        """Retrieve stored chunks for a given source PDF filename."""
        result = self.collection.get(
            where={"source": source},
            limit=limit,
            include=["documents", "metadatas"],
        )
        ids = result.get("ids") or []
        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []
        return [
            {"id": chunk_id, "text": doc, "metadata": meta}
            for chunk_id, doc, meta in zip(ids, documents, metadatas)
        ]

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Search the collection by embedding and return ranked chunk records."""
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        result = self.collection.query(**kwargs)
        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        records: list[dict[str, Any]] = []
        for chunk_id, doc, meta, dist in zip(ids, documents, metadatas, distances):
            records.append(
                {
                    "id": chunk_id,
                    "text": doc,
                    "metadata": meta,
                    "distance": float(dist),
                    "similarity": 1.0 - float(dist),
                }
            )
        return records

    @staticmethod
    def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
        """Ensure all metadata values conform to ChromaDB primitive types."""
        sanitized: dict[str, str | int | float | bool] = {}
        for key, value in metadata.items():
            if value is None:
                continue
            if isinstance(value, (str, int, float, bool)):
                sanitized[key] = value
            else:
                sanitized[key] = str(value)
        return sanitized
