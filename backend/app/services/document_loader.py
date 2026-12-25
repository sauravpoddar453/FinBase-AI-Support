"""PDF document loader combining PyMuPDF (text/layout) and pdfplumber (tables)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pdfplumber
import pymupdf

from app.config import PDF_CATEGORY_MAP

_BROKEN_PLUMBER_RUPEE_RE = re.compile(r"(?<![A-Za-z0-9])n(?=\d)")
_CID_BULLET_RE = re.compile(r"\(cid:127\)")


def _clean_table_cell(cell: str | None) -> str:
    """Normalize whitespace and fix pdfplumber-specific glyph artifacts inside a cell."""
    if not cell:
        return ""
    cleaned = re.sub(r"\s+", " ", cell).strip()
    cleaned = _CID_BULLET_RE.sub("•", cleaned)
    cleaned = _BROKEN_PLUMBER_RUPEE_RE.sub("₹", cleaned)
    return cleaned


def _format_table_rows(headers: list[str], data_rows: list[list[str]]) -> str:
    """Convert extracted table rows into structured key-value lines preserving headers."""
    valid_headers = [h if h else f"Column_{i + 1}" for i, h in enumerate(headers)]
    lines = [f"[TABLE] Columns: {' | '.join(valid_headers)}"]
    for row in data_rows:
        if not any(cell.strip() for cell in row):
            continue
        pairs: list[str] = []
        for idx, header in enumerate(valid_headers):
            val = row[idx] if idx < len(row) else ""
            pairs.append(f"{header}: {val}")
        lines.append(" | ".join(pairs))
    return "\n".join(lines)


def _point_inside_any_bbox(
    x: float,
    y: float,
    bboxes: list[tuple[float, float, float, float]],
    tolerance: float = 2.0,
) -> bool:
    """Return True if (x, y) lies inside any table bounding box within tolerance."""
    for x0, top, x1, bottom in bboxes:
        if (x0 - tolerance) <= x <= (x1 + tolerance) and (top - tolerance) <= y <= (
            bottom + tolerance
        ):
            return True
    return False


def _extract_document_metadata(first_page_text: str) -> dict[str, str]:
    """Extract document code and effective date from page 1 if present."""
    meta: dict[str, str] = {}
    code_match = re.search(r"Document Code:\s*([A-Z0-9\-]+)", first_page_text)
    if code_match:
        meta["doc_code"] = code_match.group(1).strip()
    date_match = re.search(r"Effective Date:\s*([^\n]+)", first_page_text)
    if date_match:
        meta["effective_date"] = date_match.group(1).strip()
    return meta


def load_pdf_document(pdf_path: str | Path, category: str | None = None) -> list[dict[str, Any]]:
    """Extract page-level text and structured tables from a single PDF file."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    source_name = path.name
    resolved_category = category or PDF_CATEGORY_MAP.get(source_name, "general")

    page_records: list[dict[str, Any]] = []
    last_table_headers: list[str] | None = None
    doc_level_meta: dict[str, str] = {}

    fitz_doc = pymupdf.open(str(path))
    try:
        with pdfplumber.open(str(path)) as plumber_doc:
            for page_idx, (fitz_page, plumber_page) in enumerate(
                zip(fitz_doc, plumber_doc.pages), start=1
            ):
                if page_idx == 1:
                    doc_level_meta = _extract_document_metadata(fitz_page.get_text("text"))

                found_tables = plumber_page.find_tables()
                table_bboxes: list[tuple[float, float, float, float]] = []
                page_elements: list[tuple[float, str]] = []

                # Track non-table text blocks first so we know if a top-of-page table is a continuation
                raw_blocks = fitz_page.get_text("blocks")
                raw_table_bboxes = [tuple(t.bbox) for t in found_tables]

                prose_y_positions: list[float] = []
                for block in raw_blocks:
                    bx0, by0, bx1, by1, btext, _, block_type = block
                    if block_type != 0 or not btext or not btext.strip():
                        continue
                    cx = (bx0 + bx1) / 2.0
                    cy = (by0 + by1) / 2.0
                    if not _point_inside_any_bbox(cx, cy, raw_table_bboxes):
                        page_elements.append((float(by0), btext.strip()))
                        prose_y_positions.append(float(by0))

                min_prose_y = min(prose_y_positions) if prose_y_positions else float("inf")

                for table_obj in found_tables:
                    bbox = tuple(table_obj.bbox)
                    table_bboxes.append(bbox)
                    raw_rows = table_obj.extract() or []
                    cleaned_rows = [
                        [_clean_table_cell(cell) for cell in row]
                        for row in raw_rows
                        if row and any((cell or "").strip() for cell in row)
                    ]
                    if not cleaned_rows:
                        continue

                    top_y = float(bbox[1])
                    first_row = cleaned_rows[0]
                    is_continuation = (
                        top_y < 60.0
                        and top_y < min_prose_y
                        and last_table_headers is not None
                        and len(first_row) == len(last_table_headers)
                        and first_row != last_table_headers
                    )

                    if is_continuation and last_table_headers is not None:
                        headers = last_table_headers
                        data_rows = cleaned_rows
                    else:
                        headers = first_row
                        data_rows = cleaned_rows[1:]
                        last_table_headers = headers

                    if data_rows:
                        formatted_table = _format_table_rows(headers, data_rows)
                        page_elements.append((top_y, formatted_table))

                page_elements.sort(key=lambda item: item[0])
                combined_text = "\n\n".join(text for _, text in page_elements if text.strip())

                metadata: dict[str, Any] = {
                    "source": source_name,
                    "page": page_idx,
                    "category": resolved_category,
                }
                metadata.update(doc_level_meta)

                page_records.append({"text": combined_text, "metadata": metadata})
    finally:
        fitz_doc.close()

    return page_records


def load_all_pdfs(data_dir: str | Path) -> list[dict[str, Any]]:
    """Load all PDF files inside `data_dir` in deterministic filename order."""
    directory = Path(data_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Data directory not found: {directory}")

    pdf_files = sorted(directory.glob("*.pdf"))
    all_records: list[dict[str, Any]] = []
    for pdf_file in pdf_files:
        all_records.extend(load_pdf_document(pdf_file))
    return all_records
