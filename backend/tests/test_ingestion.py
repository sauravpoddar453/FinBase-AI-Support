"""Unit tests for PDF extraction, preprocessing, chunking, and vector store deduplication."""

from __future__ import annotations

from pathlib import Path

from app.config import PDF_CATEGORY_MAP, get_settings
from app.services.chunking import chunk_document
from app.services.document_loader import load_pdf_document
from app.services.preprocessing import clean_text, fix_rupee_symbols, preprocess_documents
from app.services.vector_store import VectorStoreService, compute_file_hash


def test_fix_rupee_symbols_preserves_financial_tokens() -> None:
    raw = "Deposit I1,000 up to ■50,00,000; 3.49% per month; 18% GST; T+2 business days."
    fixed = fix_rupee_symbols(raw)
    assert "₹1,000" in fixed
    assert "₹50,00,000" in fixed
    assert "3.49%" in fixed
    assert "18% GST" in fixed
    assert "T+2 business days" in fixed


def test_clean_text_preserves_headings_and_policy_codes() -> None:
    raw = (
        "Section 6.2: Foreclosure Charges & Rules\n\n"
        "• Foreclosure charge is 3% of outstanding principal\n"
        "prior to 24 months. [Clause PL-REG-001]\n"
        "• Bounce fee: **I500 + 18% GST**."
    )
    cleaned = clean_text(raw)
    assert "Section 6.2: Foreclosure Charges & Rules" in cleaned
    assert "3% of outstanding principal prior to 24 months." in cleaned
    assert "PL-REG-001" in cleaned
    assert "₹500 + 18% GST" in cleaned


def test_pdf_extraction_and_section_chunking_all_six_datasets() -> None:
    settings = get_settings()
    for filename, expected_category in PDF_CATEGORY_MAP.items():
        pdf_path = settings.data_dir / filename
        assert pdf_path.exists(), f"Missing dataset {pdf_path}"

        pages = load_pdf_document(pdf_path)
        assert len(pages) >= 25
        assert pages[0]["metadata"]["source"] == filename
        assert pages[0]["metadata"]["category"] == expected_category

        cleaned = preprocess_documents(pages)
        chunks = chunk_document(cleaned)
        assert len(chunks) > 50
        assert any(c["metadata"].get("has_table") for c in chunks)
        assert all(c["metadata"]["source"] == filename for c in chunks)
        assert all(c["metadata"]["category"] == expected_category for c in chunks)
        assert all(c["metadata"].get("section") for c in chunks)


def test_vector_store_hash_deduplication(tmp_path: Path) -> None:
    settings = get_settings()
    sample_pdf = settings.data_dir / "sample_1.pdf"
    file_hash = compute_file_hash(sample_pdf)

    store = VectorStoreService(persist_directory=tmp_path, collection_name="test_dedup")
    assert store.is_document_up_to_date("sample_1.pdf", file_hash) is False

    chunks = [
        {
            "id": "sample_1.pdf::chunk_0000",
            "text": "Minimum deposit is ₹1,000.",
            "metadata": {
                "source": "sample_1.pdf",
                "page": 1,
                "section": "Section 1: Fixed Deposit Tenures",
                "category": "fixed_deposits_wealth",
                "file_hash": file_hash,
            },
        }
    ]
    store.upsert_chunks(chunks, [[0.1] * 384])
    assert store.count() == 1
    assert store.is_document_up_to_date("sample_1.pdf", file_hash) is True
    assert store.is_document_up_to_date("sample_1.pdf", "stale_hash") is False
