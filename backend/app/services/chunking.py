"""Section-aware document chunking preserving headings, FAQs, and table rows."""

from __future__ import annotations

import re
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings

_SECTION_HEADING_RE = re.compile(
    r"^(Section\s+(?:[A-Z0-9\-]+|\d+(?:\.\d+)?)\s*:[^\n]+|\d+\.\d+\s+[A-Z][^\n]+)$"
)
_TOC_HEADING_RE = re.compile(r"^Table of Contents\b", re.IGNORECASE)
_FAQ_HEADER_RE = re.compile(r"^(Q\d{3})\s*:")
_POLICY_CODE_RE = re.compile(r"\b(?:FB-[A-Z0-9\-]+|[A-Z]{2,4}-(?:POL|SOP|RULE|REG|ERR|SEC|OPS|VAL|AUD|LOG|DIR|CAT|SEBI|REC|BILL|WLTH)-\d+[A-Za-z0-9\-]*)\b")


def _extract_policy_codes(text: str) -> str:
    """Return deduplicated comma-separated policy/clause codes found in text."""
    seen: dict[str, None] = {}
    for code in _POLICY_CODE_RE.findall(text):
        seen.setdefault(code, None)
    return ", ".join(seen.keys())


def _is_section_heading(line: str) -> bool:
    """Return True if line is a top-level or subsection heading (excluding TOC bullets)."""
    stripped = line.strip()
    if stripped.startswith(("•", "-", "*")):
        return False
    return bool(_SECTION_HEADING_RE.match(stripped) or _TOC_HEADING_RE.match(stripped))


def _group_document_sections(page_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group preprocessed page blocks into section-scoped logical blocks across pages."""
    if not page_records:
        return []

    first_meta = page_records[0]["metadata"]
    current_section = "Document Overview"
    units: list[dict[str, Any]] = []
    current_faq: dict[str, Any] | None = None

    def flush_faq() -> None:
        nonlocal current_faq
        if current_faq is not None:
            units.append(current_faq)
            current_faq = None

    for record in page_records:
        page_num = int(record["metadata"]["page"])
        blocks = [b.strip() for b in record["text"].split("\n\n") if b.strip()]

        for block in blocks:
            lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
            idx = 0
            while idx < len(lines):
                line = lines[idx]

                if _is_section_heading(line):
                    flush_faq()
                    current_section = line
                    # Keep heading attached to subsequent content in same section
                    units.append(
                        {
                            "kind": "heading",
                            "text": line,
                            "section": current_section,
                            "page": page_num,
                            "base_meta": first_meta,
                        }
                    )
                    idx += 1
                    continue

                faq_match = _FAQ_HEADER_RE.match(line)
                if faq_match:
                    flush_faq()
                    current_faq = {
                        "kind": "faq",
                        "faq_id": faq_match.group(1),
                        "lines": [line],
                        "section": current_section,
                        "page": page_num,
                        "base_meta": first_meta,
                    }
                    idx += 1
                    continue

                if line.startswith("[TABLE]"):
                    flush_faq()
                    table_lines = lines[idx:]
                    units.append(
                        {
                            "kind": "table",
                            "lines": table_lines,
                            "section": current_section,
                            "page": page_num,
                            "base_meta": first_meta,
                        }
                    )
                    break

                if current_faq is not None:
                    current_faq["lines"].append(line)
                    idx += 1
                    continue

                # Regular prose / bullet lines under current section
                prose_lines: list[str] = []
                while idx < len(lines):
                    cand = lines[idx]
                    if _is_section_heading(cand) or _FAQ_HEADER_RE.match(cand) or cand.startswith("[TABLE]"):
                        break
                    prose_lines.append(cand)
                    idx += 1

                if prose_lines:
                    units.append(
                        {
                            "kind": "prose",
                            "text": "\n".join(prose_lines),
                            "section": current_section,
                            "page": page_num,
                            "base_meta": first_meta,
                        }
                    )

    flush_faq()
    return units


def _split_table_preserving_rows(
    table_lines: list[str],
    section: str,
    chunk_size: int,
) -> list[str]:
    """Split a table along row boundaries so every chunk keeps column headers and section context."""
    header_line = table_lines[0] if table_lines and table_lines[0].startswith("[TABLE]") else ""
    data_rows = table_lines[1:] if header_line else table_lines
    prefix = f"[{section}]\n{header_line}" if header_line else f"[{section}]"

    chunks: list[str] = []
    current_lines: list[str] = [prefix]
    current_len = len(prefix)

    for row in data_rows:
        row_len = len(row) + 1
        if len(current_lines) > 1 and current_len + row_len > chunk_size:
            chunks.append("\n".join(current_lines))
            current_lines = [prefix, row]
            current_len = len(prefix) + row_len
        else:
            current_lines.append(row)
            current_len += row_len

    if len(current_lines) > 1 or not data_rows:
        chunks.append("\n".join(current_lines))
    return chunks


def chunk_document(
    page_records: list[dict[str, Any]],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[dict[str, Any]]:
    """Split one preprocessed PDF's page records into section-aware chunks with metadata."""
    settings = get_settings()
    resolved_size = chunk_size or settings.chunk_size
    resolved_overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=resolved_size,
        chunk_overlap=resolved_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    units = _group_document_sections(page_records)
    raw_chunks: list[dict[str, Any]] = []

    prose_buffer: list[str] = []
    prose_has_body: bool = False
    prose_section: str = ""
    prose_page: int = 1
    prose_base_meta: dict[str, Any] = {}

    def flush_prose_buffer() -> None:
        nonlocal prose_buffer, prose_has_body
        if not prose_buffer:
            return
        if not prose_has_body:
            # Heading alone with no prose body; subsequent table/FAQ already carries [section]
            prose_buffer = []
            return
        combined = "\n\n".join(prose_buffer).strip()
        prose_buffer = []
        prose_has_body = False
        if not combined:
            return

        if len(combined) <= resolved_size:
            pieces = [combined]
        else:
            pieces = splitter.split_text(combined)

        for piece in pieces:
            text_out = piece.strip()
            if prose_section and prose_section not in text_out and prose_section != "Document Overview":
                text_out = f"[{prose_section}]\n{text_out}"
            raw_chunks.append(
                {
                    "text": text_out,
                    "page": prose_page,
                    "section": prose_section,
                    "base_meta": prose_base_meta,
                    "has_table": False,
                    "faq_id": "",
                }
            )

    for unit in units:
        kind = unit["kind"]
        section = unit["section"]
        page = unit["page"]
        base_meta = unit["base_meta"]

        if kind == "heading":
            if prose_buffer and prose_section != section:
                flush_prose_buffer()
            if not prose_buffer:
                prose_section = section
                prose_page = page
                prose_base_meta = base_meta
                prose_has_body = False
            prose_buffer.append(unit["text"])
            continue

        if kind == "prose":
            if prose_buffer and prose_section != section:
                flush_prose_buffer()
            if not prose_buffer:
                prose_section = section
                prose_page = page
                prose_base_meta = base_meta
            prose_has_body = True
            prose_buffer.append(unit["text"])
            continue

        # Tables and FAQs flush any pending prose first so they stay intact
        flush_prose_buffer()

        if kind == "table":
            table_texts = _split_table_preserving_rows(
                unit["lines"], section=section, chunk_size=resolved_size
            )
            for table_text in table_texts:
                raw_chunks.append(
                    {
                        "text": table_text,
                        "page": page,
                        "section": section,
                        "base_meta": base_meta,
                        "has_table": True,
                        "faq_id": "",
                    }
                )
        elif kind == "faq":
            faq_text = "\n".join(unit["lines"]).strip()
            faq_header = f"[{section}]\n{faq_text}" if section != "Document Overview" else faq_text
            if len(faq_header) <= resolved_size + 150:
                faq_pieces = [faq_header]
            else:
                faq_pieces = [
                    piece if section in piece else f"[{section}]\n{piece}"
                    for piece in splitter.split_text(faq_text)
                ]
            for piece in faq_pieces:
                raw_chunks.append(
                    {
                        "text": piece,
                        "page": page,
                        "section": section,
                        "base_meta": base_meta,
                        "has_table": False,
                        "faq_id": unit["faq_id"],
                    }
                )

    flush_prose_buffer()

    final_chunks: list[dict[str, Any]] = []
    source_name = page_records[0]["metadata"]["source"] if page_records else "unknown.pdf"
    for idx, item in enumerate(raw_chunks):
        meta = dict(item["base_meta"])
        meta["page"] = item["page"]
        meta["section"] = item["section"]
        meta["chunk_index"] = idx
        meta["has_table"] = bool(item["has_table"])
        if item["faq_id"]:
            meta["faq_id"] = item["faq_id"]
        policy_codes = _extract_policy_codes(item["text"])
        if policy_codes:
            meta["policy_codes"] = policy_codes

        final_chunks.append(
            {
                "id": f"{source_name}::chunk_{idx:04d}",
                "text": item["text"],
                "metadata": meta,
            }
        )

    return final_chunks


def chunk_documents_by_source(
    preprocessed_records: list[dict[str, Any]],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[dict[str, Any]]:
    """Group page records by `source` and chunk each PDF in section-aware order."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in preprocessed_records:
        src = record["metadata"]["source"]
        grouped.setdefault(src, []).append(record)

    all_chunks: list[dict[str, Any]] = []
    for src in sorted(grouped.keys()):
        pages = sorted(grouped[src], key=lambda rec: rec["metadata"]["page"])
        all_chunks.extend(chunk_document(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    return all_chunks
