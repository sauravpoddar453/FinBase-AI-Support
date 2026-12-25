"""Text cleaning and normalization preserving financial values and policy structure."""

from __future__ import annotations

import re
from typing import Any

# Broken rupee symbols rendered by PDF text extractors:
# - Missing glyph boxes (■, □, ▮, ) before digits
# - PyMuPDF's ToUnicode fallback mapping ₹ -> 'I' right before digits
_BROKEN_BOX_RUPEE_RE = re.compile(r"[\u25a0\u25a1\u25ae\ufffd]\s*(?=\d)")
_PYMUPDF_I_RUPEE_RE = re.compile(r"(?<![A-Za-z0-9])I(?=\d)")

_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_PAGE_NUMBER_LINE_RE = re.compile(r"^\s*(?:Page\s+)?\d+(?:\s*(?:/|of)\s*\d+)?\s*$", re.IGNORECASE)
_TOC_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\(#section-[^\)]+\)")
_BOLD_MARKDOWN_RE = re.compile(r"\*\*([^*]+)\*\*")

_HEADING_OR_BLOCK_START_RE = re.compile(
    r"^(?:"
    r"Section\s+(?:[A-Z0-9\-]+|\d+(?:\.\d+)?)\s*:|"
    r"\d+\.\d+\s+[A-Z]|"
    r"Q\d{3}\s*:|"
    r"Table of Contents\b|"
    r"Document Code\s*:|"
    r"Effective Date\s*:|"
    r"Issuing Authority\s*:|"
    r"Classification\s*:|"
    r"\[TABLE\]|"
    r"•\s|"
    r"[-*]\s|"
    r"\d+\.\s+"
    r")"
)


def fix_rupee_symbols(text: str) -> str:
    """Repair broken rupee symbol renderings without modifying numeric values."""
    fixed = _BROKEN_BOX_RUPEE_RE.sub("₹", text)
    fixed = _PYMUPDF_I_RUPEE_RE.sub("₹", fixed)
    return fixed


def _split_inline_markers(block: str) -> list[str]:
    """Ensure headings, FAQs, and bullets packed inside one block start on new lines."""
    # Insert line breaks before inline bullets or FAQ markers when PDF blocks merge them
    text = re.sub(r"\s+(•\s+)", r"\n\1", block)
    text = re.sub(r"\s+(Q\d{3}\s*:)", r"\n\1", text)
    text = re.sub(r"\s+(Section\s+(?:[A-Z0-9\-]+|\d+(?:\.\d+)?)\s*:)", r"\n\1", text)
    return [line.strip() for line in text.split("\n") if line.strip()]


def _unwrap_block_lines(lines: list[str]) -> str:
    """Join wrapped sentence lines within a block while keeping structural boundaries."""
    if not lines:
        return ""
    if lines[0].startswith("[TABLE]"):
        return "\n".join(lines)

    merged: list[str] = []
    for line in lines:
        if _PAGE_NUMBER_LINE_RE.match(line):
            continue
        if not merged:
            merged.append(line)
            continue

        prev = merged[-1]
        starts_new_item = bool(_HEADING_OR_BLOCK_START_RE.match(line))
        prev_is_heading = bool(
            re.match(
                r"^(?:Section\s+(?:[A-Z0-9\-]+|\d+(?:\.\d+)?)\s*:|\d+\.\d+\s+[A-Z]|Table of Contents\b|Document Code\s*:|Effective Date\s*:|Issuing Authority\s*:|Classification\s*:)",
                prev,
            )
        )
        # Allow multi-line FAQ questions (e.g. ending with "(Payment incident case\n1)") to unwrap
        prev_is_open_faq = bool(re.match(r"^Q\d{3}\s*:", prev)) and not prev.endswith(("?", ")"))

        if starts_new_item or (prev_is_heading and not prev_is_open_faq):
            merged.append(line)
        else:
            merged[-1] = f"{prev} {line}"

    return "\n".join(merged)


def clean_text(text: str) -> str:
    """Clean whitespace and broken PDF line wraps while preserving financial tokens and headings."""
    if not text:
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    normalized = fix_rupee_symbols(normalized)
    normalized = _TOC_MARKDOWN_LINK_RE.sub(r"\1", normalized)
    normalized = _BOLD_MARKDOWN_RE.sub(r"\1", normalized)

    raw_blocks = re.split(r"\n{2,}", normalized)
    cleaned_blocks: list[str] = []

    for block in raw_blocks:
        collapsed_lines = [
            _MULTI_SPACE_RE.sub(" ", line).strip()
            for line in block.split("\n")
            if line.strip()
        ]
        if not collapsed_lines:
            continue

        if collapsed_lines[0].startswith("[TABLE]"):
            cleaned_blocks.append("\n".join(collapsed_lines))
            continue

        expanded_lines: list[str] = []
        for line in collapsed_lines:
            expanded_lines.extend(_split_inline_markers(line))

        unwrapped = _unwrap_block_lines(expanded_lines)
        if unwrapped.strip():
            cleaned_blocks.append(unwrapped.strip())

    result = "\n\n".join(cleaned_blocks)
    return _MULTI_NEWLINE_RE.sub("\n\n", result).strip()


def preprocess_documents(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Clean extracted page records while preserving all source metadata."""
    cleaned_records: list[dict[str, Any]] = []
    for record in records:
        cleaned = clean_text(record.get("text", ""))
        if not cleaned:
            continue
        cleaned_records.append(
            {
                "text": cleaned,
                "metadata": dict(record.get("metadata", {})),
            }
        )
    return cleaned_records
