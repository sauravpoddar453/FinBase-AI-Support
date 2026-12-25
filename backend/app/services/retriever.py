"""Semantic retrieval service with category routing, relevance thresholding, and deduplication."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from app.config import get_settings
from app.services.embeddings import EmbeddingService, get_embedding_service
from app.services.vector_store import VectorStoreService

_CATEGORY_PATTERNS: dict[str, tuple[str, ...]] = {
    "fixed_deposits_wealth": (
        r"\bfixed deposit",
        r"\bfd\b",
        r"\bsenior citizen",
        r"\bpremature\b",
        r"\bform\s*15[gh]\b",
        r"\btds\b",
        r"\bmutual fund",
        r"\bsip\b",
        r"\bdigital gold\b",
        r"\bmmtc\b",
        r"\bdicgc\b",
        r"\bcrypto",
        r"\bbitcoin\b",
        r"\bethereum\b",
        r"\bagricultural\b",
        r"\bfarmland\b",
        r"\bintraday\b",
        r"\bwealth\b",
    ),
    "payments_upi": (
        r"\bupi\b",
        r"\bauto[- ]?reversal\b",
        r"\bnpci\b",
        r"\bu69\b",
        r"\bu16\b",
        r"\bu30\b",
        r"\bu88\b",
        r"\bchargeback\b",
        r"\bprovisional credit\b",
        r"\bmerchant dispute\b",
        r"\bfailed transaction\b",
        r"\bpin reset\b",
        r"\bcooling period\b",
        r"\bpay-err\b",
    ),
    "credit_cards": (
        r"\bcredit card",
        r"\bfinbase neo\b",
        r"\bfinbase luxe\b",
        r"\bfinbase metal\b",
        r"\blounge\b",
        r"\bforeign currency markup\b",
        r"\bforex markup\b",
        r"\bminimum amount due\b",
        r"\bmad\b",
        r"\bgrace period\b",
        r"\bapr\b",
        r"\bcash advance\b",
        r"\bcontactless\b",
        r"\btap[- ]?to[- ]?pay\b",
        r"\bcardholder\b",
        r"\bannual fee\b",
    ),
    "savings_banking": (
        r"\bsavings account",
        r"\bzero[- ]?balance\b",
        r"\bmab\b",
        r"\bminimum average balance\b",
        r"\batm\b",
        r"\bimps\b",
        r"\bneft\b",
        r"\brtgs\b",
        r"\bvirtual debit\b",
        r"\bphysical debit\b",
        r"\baccount closure\b",
        r"\bdaily balance slab\b",
    ),
    "personal_loans": (
        r"\bpersonal loan",
        r"\bforeclos",
        r"\bpart[- ]?prepayment\b",
        r"\bprepayment\b",
        r"\bemi\b",
        r"\bcibil\b",
        r"\bexperian\b",
        r"\bfoir\b",
        r"\bnach\b",
        r"\bno[- ]?objection certificate\b",
        r"\bnoc\b",
        r"\bloan slab\b",
        r"\bpl-(?:micro|core|prime|executive)\b",
        r"\bprocessing fee\b",
    ),
    "kyc_security": (
        r"\bkyc\b",
        r"\bvideo kyc\b",
        r"\bv-kyc\b",
        r"\bovd\b",
        r"\bofficially valid document",
        r"\baadhaar\b",
        r"\bpan card\b",
        r"\bdriving license\b",
        r"\bvoter id\b",
        r"\bdormant\b",
        r"\binactive\b",
        r"\breactivat",
        r"\bzero liability\b",
        r"\bfraud\b",
        r"\b2fa\b",
        r"\btwo[- ]?factor\b",
        r"\baes[- ]?256\b",
        r"\btls\s*1\.3\b",
    ),
}

_COMPILED_CATEGORY_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    cat: [re.compile(pat, re.IGNORECASE) for pat in patterns]
    for cat, patterns in _CATEGORY_PATTERNS.items()
}


def detect_categories(query: str) -> list[str]:
    """Identify matching FinBase product categories from query text."""
    matched: list[str] = []
    for category, patterns in _COMPILED_CATEGORY_PATTERNS.items():
        if any(pattern.search(query) for pattern in patterns):
            matched.append(category)
    return matched


_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "if", "in", "is", "it", "me", "my", "of",
        "on", "or", "the", "to", "what", "when", "which", "who", "will", "with",
    }
)


def _lexical_overlap(query: str, text: str) -> float:
    """Compute fraction of non-stopword query tokens present in `text`."""
    q_tokens = {
        tok for tok in re.findall(r"[a-z0-9]+", query.lower())
        if len(tok) > 1 and tok not in _STOPWORDS
    }
    if not q_tokens:
        return 0.0
    t_tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    return len(q_tokens & t_tokens) / len(q_tokens)


def _content_fingerprint(text: str) -> str:
    """Normalize FAQ/boilerplate numbering so repeated clones collapse cleanly."""
    faq_match = re.search(r"\bQ\d{3}\s*:\s*([^\n]+)", text)
    if faq_match:
        headline = re.sub(r"\([^)]*\d+[^)]*\)", "", faq_match.group(1))
        return "faq:" + re.sub(r"\s+", " ", headline).strip().lower()

    normalized = re.sub(
        r"\b[A-Z]{2,4}-(?:POL|SOP|RULE|REG|ERR|SEC|OPS|VAL|AUD|LOG|DIR|CAT|SEBI|REC|BILL|WLTH|STD)-\d+\b",
        "CODE",
        text,
    )
    normalized = re.sub(r"\b(?:PL|WLT|SAV)-(?:0?\d+|CAT-\d+)\b", "TIER", normalized)
    normalized = re.sub(r"\bRisk Level \d+\b", "Risk Level X", normalized)
    normalized = re.sub(r"\bnode \d+\b", "node X", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip().lower()
    return normalized[:260]


@dataclass
class RetrievalResult:
    """Structured retrieval outcome including threshold decision and filter metadata."""

    query: str
    chunks: list[dict[str, Any]] = field(default_factory=list)
    is_sufficient: bool = False
    top_similarity: float = 0.0
    applied_filter: dict[str, Any] | None = None


class RetrieverService:
    """Retrieves relevant FinBase policy chunks from ChromaDB."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: VectorStoreService | None = None,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> None:
        settings = get_settings()
        self.embedding_service = embedding_service or get_embedding_service()
        self.vector_store = vector_store or VectorStoreService()
        self.top_k = top_k if top_k is not None else settings.retrieval_top_k
        self.similarity_threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else settings.retrieval_similarity_threshold
        )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        category: str | None = None,
        use_category_filter: bool = True,
        similarity_threshold: float | None = None,
    ) -> RetrievalResult:
        """Embed `query` and retrieve top relevant chunks passing the similarity threshold."""
        cleaned_query = " ".join(query.strip().split())
        if not cleaned_query:
            return RetrievalResult(query=cleaned_query, is_sufficient=False)

        k = top_k if top_k is not None else self.top_k
        threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self.similarity_threshold
        )

        query_embedding = self.embedding_service.embed_query(cleaned_query)
        candidate_k = max(k * 10, 40)

        where_filter: dict[str, Any] | None = None
        candidates: list[dict[str, Any]] = []

        if category:
            where_filter = {"category": category}
            candidates = self.vector_store.query(
                query_embedding=query_embedding,
                top_k=candidate_k,
                where=where_filter,
            )
        elif use_category_filter:
            detected = detect_categories(cleaned_query)
            if len(detected) == 1:
                where_filter = {"category": detected[0]}
                candidates = self.vector_store.query(
                    query_embedding=query_embedding,
                    top_k=candidate_k,
                    where=where_filter,
                )
            elif len(detected) > 1:
                # Query each detected category so one dominant PDF doesn't crowd out others
                where_filter = {"category": {"$in": detected}}
                per_cat_limit = max(2, k // len(detected))
                merged: list[dict[str, Any]] = []
                for cat in detected:
                    cat_hits = self.vector_store.query(
                        query_embedding=query_embedding,
                        top_k=candidate_k,
                        where={"category": cat},
                    )
                    cat_relevant = [c for c in cat_hits if float(c["similarity"]) >= threshold]
                    merged.extend(self._deduplicate_candidates(cat_relevant, limit=per_cat_limit))
                merged.sort(key=lambda item: float(item["similarity"]), reverse=True)
                candidates = merged
            else:
                candidates = self.vector_store.query(
                    query_embedding=query_embedding,
                    top_k=candidate_k,
                    where=None,
                )
        else:
            candidates = self.vector_store.query(
                query_embedding=query_embedding,
                top_k=candidate_k,
                where=None,
            )

        # Fallback to unfiltered cross-document search if category-filtered search missed
        if where_filter is not None and (
            not candidates or float(candidates[0]["similarity"]) < threshold
        ):
            unfiltered = self.vector_store.query(
                query_embedding=query_embedding,
                top_k=candidate_k,
                where=None,
            )
            if unfiltered and (
                not candidates
                or float(unfiltered[0]["similarity"]) > float(candidates[0]["similarity"])
            ):
                candidates = unfiltered
                where_filter = None

        if not candidates:
            return RetrievalResult(
                query=cleaned_query,
                is_sufficient=False,
                top_similarity=0.0,
                applied_filter=where_filter,
            )

        top_similarity = max(float(c["similarity"]) for c in candidates)
        relevant = [c for c in candidates if float(c["similarity"]) >= threshold]
        for item in relevant:
            overlap = _lexical_overlap(cleaned_query, item["text"])
            table_bonus = (
                0.03
                if item.get("metadata", {}).get("has_table") and overlap >= 0.2
                else 0.0
            )
            item["hybrid_score"] = float(item["similarity"]) + 0.12 * overlap + table_bonus
        relevant.sort(key=lambda item: float(item.get("hybrid_score", item["similarity"])), reverse=True)
        deduped = self._deduplicate_candidates(relevant, limit=k)

        return RetrievalResult(
            query=cleaned_query,
            chunks=deduped,
            is_sufficient=len(deduped) > 0 and top_similarity >= threshold,
            top_similarity=top_similarity,
            applied_filter=where_filter,
        )

    @staticmethod
    def _deduplicate_candidates(
        candidates: list[dict[str, Any]],
        limit: int,
    ) -> list[dict[str, Any]]:
        """Drop TOC/stub entries (when content exists) and near-identical repeated clones."""
        non_toc = [
            c
            for c in candidates
            if str(c.get("metadata", {}).get("section", "")).lower() != "table of contents"
            and not c["text"].strip().endswith("•")
            and len(c["text"].strip()) >= 85
        ]
        pool = non_toc if non_toc else candidates

        tables_by_section: set[tuple[str, str]] = {
            (
                str(c.get("metadata", {}).get("source", "")),
                str(c.get("metadata", {}).get("section", "")),
            )
            for c in pool
            if c.get("metadata", {}).get("has_table")
        }

        selected: list[dict[str, Any]] = []
        seen_fingerprints: set[str] = set()
        prose_per_table_section: dict[tuple[str, str], int] = {}

        for chunk in pool:
            meta = chunk.get("metadata", {})
            sec_key = (str(meta.get("source", "")), str(meta.get("section", "")))
            if not meta.get("has_table") and sec_key in tables_by_section:
                has_numeric_facts = bool(re.search(r"₹|\d+(?:\.\d+)?%", chunk["text"]))
                if prose_per_table_section.get(sec_key, 0) >= 1 and not has_numeric_facts:
                    continue
                prose_per_table_section[sec_key] = prose_per_table_section.get(sec_key, 0) + 1

            fp = _content_fingerprint(chunk["text"])
            if fp in seen_fingerprints:
                continue
            seen_fingerprints.add(fp)
            selected.append(chunk)
            if len(selected) >= limit:
                break

        return selected


@lru_cache(maxsize=1)
def get_retriever_service() -> RetrieverService:
    """Return a cached singleton RetrieverService instance."""
    return RetrieverService()
