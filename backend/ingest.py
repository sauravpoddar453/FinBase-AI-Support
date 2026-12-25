"""Ingestion CLI for loading, preprocessing, chunking, embedding, and indexing PDFs."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# Ensure `app` package is importable whether invoked from repo root or `backend/`
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.services.chunking import chunk_document
from app.services.document_loader import load_pdf_document
from app.services.embeddings import get_embedding_service
from app.services.preprocessing import preprocess_documents
from app.services.retriever import _content_fingerprint
from app.services.vector_store import VectorStoreService, compute_file_hash


def _deduplicate_chunks_for_indexing(chunks: list[dict]) -> list[dict]:
    """Collapse repeated FAQ/boilerplate clones before embedding while keeping tables and primary sections."""
    deduped: list[dict] = []
    seen_keys: set[tuple[str, str]] = set()
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        section = str(meta.get("section", ""))
        if section.lower() == "table of contents" or len(chunk["text"].strip()) < 40:
            continue
        if meta.get("has_table"):
            deduped.append(chunk)
            continue
        key = (section, _content_fingerprint(chunk["text"]))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(chunk)
    return deduped


def ingest_pdfs(force: bool = False) -> dict[str, int]:
    """Run the full ingestion pipeline for all PDFs in the configured data directory."""
    settings = get_settings()
    pdf_files = sorted(settings.data_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {settings.data_dir}")

    embedding_service = get_embedding_service()
    vector_store = VectorStoreService()

    stats: dict[str, int] = {}
    for pdf_path in pdf_files:
        source_name = pdf_path.name
        file_hash = compute_file_hash(pdf_path)

        if not force and vector_store.is_document_up_to_date(source_name, file_hash):
            existing_chunks = vector_store.get_chunks_by_source(source_name, limit=2000)
            stats[source_name] = len(existing_chunks)
            print(
                f"[SKIP] {source_name} already indexed and unchanged "
                f"(hash={file_hash[:12]}, chunks={len(existing_chunks)})"
            )
            continue

        raw_pages = load_pdf_document(pdf_path)
        cleaned_pages = preprocess_documents(raw_pages)
        chunks = _deduplicate_chunks_for_indexing(chunk_document(cleaned_pages))

        for chunk in chunks:
            chunk["metadata"]["file_hash"] = file_hash

        embeddings = embedding_service.embed_texts([c["text"] for c in chunks])
        vector_store.delete_document(source_name)
        inserted = vector_store.upsert_chunks(chunks, embeddings)
        stats[source_name] = inserted

        print(
            f"[INDEXED] {source_name} | category={chunks[0]['metadata']['category']} "
            f"| pages={len(raw_pages)} | chunks={inserted}"
        )

    prebuilt_path = settings.data_dir / f"{settings.chroma_collection_name}.json.gz"
    if vector_store.index_path.exists():
        shutil.copy2(vector_store.index_path, prebuilt_path)

    return stats


def print_verification_report() -> None:
    """Print total chunk count and 1 sample chunk (preferring table data) per PDF."""
    settings = get_settings()
    vector_store = VectorStoreService()
    total_chunks = vector_store.count()

    print("\n" + "=" * 80)
    print(f"CHROMA COLLECTION: {settings.chroma_collection_name}")
    print(f"PERSIST PATH:      {settings.vector_db_path}")
    print(f"TOTAL INDEXED CHUNKS: {total_chunks}")
    print("=" * 80)

    for pdf_path in sorted(settings.data_dir.glob("*.pdf")):
        source_name = pdf_path.name
        chunks = vector_store.get_chunks_by_source(source_name, limit=2000)
        table_chunks = [c for c in chunks if c["metadata"].get("has_table")]
        sample = table_chunks[0] if table_chunks else (chunks[0] if chunks else None)

        print(f"\n--- {source_name} (total_chunks={len(chunks)}, table_chunks={len(table_chunks)}) ---")
        if sample is None:
            print("No chunks found.")
            continue
        print(f"ID:       {sample['id']}")
        print(f"Metadata: {sample['metadata']}")
        print("Text:")
        print(sample["text"])


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Ingest FinBase PDFs into ChromaDB.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-index all PDFs even if their file hash matches existing records.",
    )
    args = parser.parse_args()

    ingest_pdfs(force=args.force)
    print_verification_report()


if __name__ == "__main__":
    main()
