"""Automated RAG evaluation script computing retrieval and generation metrics."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.services.llm_service import ConversationMemory, LLMService
from app.services.retriever import RetrieverService

QUESTIONS_PATH = Path(__file__).resolve().parent / "test_questions.json"
REPORT_PATH = REPO_ROOT / "EVALUATION_RESULTS.md"


def _is_chunk_relevant(chunk: dict[str, Any], case: dict[str, Any]) -> bool:
    """Determine whether a retrieved chunk matches the test case's expected source & topic."""
    meta = chunk.get("metadata", {})
    source = str(meta.get("source", ""))
    if source not in case.get("expected_sources", []):
        return False

    section_keywords = case.get("expected_section_keywords") or []
    if not section_keywords:
        return True

    haystack = f"{meta.get('section', '')} {chunk.get('text', '')}".lower()
    return any(kw.lower() in haystack for kw in section_keywords)


def _check_answer_facts(answer: str, fact_groups: list[list[str]]) -> bool:
    """Verify every required fact group has at least one matching variant in `answer`."""
    lowered = answer.lower()
    for group in fact_groups:
        if not any(variant.lower() in lowered for variant in group):
            return False
    return True


def run_evaluation(delay_seconds: float = 2.5) -> dict[str, Any]:
    """Run all 25 test cases and write `EVALUATION_RESULTS.md`."""
    settings = get_settings()
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY must be set in backend/.env to run evaluation.")

    cases: list[dict[str, Any]] = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    retriever = RetrieverService()
    memory = ConversationMemory()
    llm_service = LLMService(retriever=retriever, memory=memory)

    precision_scores: list[float] = []
    recall_scores: list[float] = []
    reciprocal_ranks: list[float] = []

    answer_correct_flags: list[bool] = []
    citation_accurate_flags: list[bool] = []
    abstention_flags: list[bool] = []

    rows: list[dict[str, Any]] = []

    for idx, case in enumerate(cases):
        if idx > 0:
            time.sleep(delay_seconds)

        question = case["question"]
        conversation_id = case.get("conversation_id")
        should_abstain = bool(case.get("should_abstain", False))

        result = llm_service.generate_answer(
            question=question,
            conversation_id=conversation_id,
        )

        # Evaluate retrieval independently on the standalone query actually searched
        retrieval = retriever.retrieve(result.standalone_query or question)
        retrieved_chunks = retrieval.chunks

        if not should_abstain:
            expected_sources = set(case.get("expected_sources", []))
            if retrieved_chunks:
                relevant_flags = [_is_chunk_relevant(c, case) for c in retrieved_chunks]
                precision_at_k = sum(relevant_flags) / len(retrieved_chunks)
                matched_sources = {
                    c["metadata"]["source"]
                    for c, rel in zip(retrieved_chunks, relevant_flags)
                    if rel
                }
                recall_at_k = (
                    len(matched_sources & expected_sources) / len(expected_sources)
                    if expected_sources
                    else 1.0
                )
                first_rank = next(
                    (rank for rank, rel in enumerate(relevant_flags, start=1) if rel),
                    None,
                )
                mrr = (1.0 / first_rank) if first_rank is not None else 0.0
            else:
                precision_at_k = 0.0
                recall_at_k = 0.0
                mrr = 0.0

            precision_scores.append(precision_at_k)
            recall_scores.append(recall_at_k)
            reciprocal_ranks.append(mrr)

            facts_ok = result.grounded and _check_answer_facts(
                result.answer, case.get("required_fact_groups", [])
            )
            cited_docs = {src["document"] for src in result.sources}
            citations_ok = bool(result.sources) and expected_sources.issubset(cited_docs)

            answer_correct_flags.append(facts_ok)
            citation_accurate_flags.append(citations_ok)

            status = "PASS" if (facts_ok and citations_ok and recall_at_k > 0) else "FAIL"
            rows.append(
                {
                    "id": case["id"],
                    "type": case["type"],
                    "question": question,
                    "expected": ", ".join(sorted(expected_sources)),
                    "actual_sources": ", ".join(sorted(cited_docs)) or "None",
                    "p_at_k": f"{precision_at_k:.2f}",
                    "r_at_k": f"{recall_at_k:.2f}",
                    "mrr": f"{mrr:.2f}",
                    "grounded": str(result.grounded),
                    "facts_ok": facts_ok,
                    "citations_ok": citations_ok,
                    "status": status,
                    "answer_preview": result.answer.replace("\n", " ")[:140],
                }
            )
        else:
            abstained = (not result.grounded) and (len(result.sources) == 0)
            abstention_flags.append(abstained)
            status = "PASS" if abstained else "FAIL"
            rows.append(
                {
                    "id": case["id"],
                    "type": case["type"],
                    "question": question,
                    "expected": "Abstain (Out-of-Scope)",
                    "actual_sources": ", ".join(s["document"] for s in result.sources) or "Abstained",
                    "p_at_k": "N/A",
                    "r_at_k": "N/A",
                    "mrr": "N/A",
                    "grounded": str(result.grounded),
                    "facts_ok": abstained,
                    "citations_ok": abstained,
                    "status": status,
                    "answer_preview": result.answer.replace("\n", " ")[:140],
                }
            )

        print(
            f"[{case['id']}] {status} | type={case['type']} | "
            f"grounded={result.grounded} | sim={result.top_similarity:.3f}"
        )

    summary = {
        "total_questions": len(cases),
        "answerable_questions": len(answer_correct_flags),
        "unanswerable_questions": len(abstention_flags),
        "top_k": settings.retrieval_top_k,
        "similarity_threshold": settings.retrieval_similarity_threshold,
        "model": settings.gemini_model,
        "precision_at_k": sum(precision_scores) / len(precision_scores),
        "recall_at_k": sum(recall_scores) / len(recall_scores),
        "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks),
        "answer_correctness": sum(answer_correct_flags) / len(answer_correct_flags),
        "citation_accuracy": sum(citation_accurate_flags) / len(citation_accurate_flags),
        "abstention_rate": sum(abstention_flags) / len(abstention_flags),
        "overall_pass_count": sum(1 for r in rows if r["status"] == "PASS"),
    }

    _write_markdown_report(summary, rows)
    return summary


def _write_markdown_report(summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    """Format evaluation metrics and per-question outcomes into `EVALUATION_RESULTS.md`."""
    lines = [
        "# FinBase RAG Evaluation Results",
        "",
        f"- **Dataset Size:** {summary['total_questions']} questions "
        f"({summary['answerable_questions']} answerable across 6 PDFs + multi-turn follow-ups, "
        f"{summary['unanswerable_questions']} out-of-scope abstention cases)",
        f"- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2`",
        f"- **LLM Model:** `{summary['model']}`",
        f"- **Retrieval Config:** `top_k={summary['top_k']}`, "
        f"`similarity_threshold={summary['similarity_threshold']}`",
        "",
        "## Aggregate Metrics",
        "",
        "| Metric | Score | Scope |",
        "| :--- | :---: | :--- |",
        f"| **Precision@{summary['top_k']}** | **{summary['precision_at_k']:.2%}** | Retrieval relevance across {summary['answerable_questions']} answerable queries |",
        f"| **Recall@{summary['top_k']}** | **{summary['recall_at_k']:.2%}** | Expected PDF coverage in top-{summary['top_k']} chunks |",
        f"| **Mean Reciprocal Rank (MRR)** | **{summary['mrr']:.4f}** | Rank quality of first relevant chunk |",
        f"| **Answer Correctness** | **{summary['answer_correctness']:.2%}** | Grounded & exact financial values/conditions matched |",
        f"| **Citation Accuracy** | **{summary['citation_accuracy']:.2%}** | Correct source PDF metadata attached |",
        f"| **Abstention Rate** | **{summary['abstention_rate']:.2%}** | Safe refusal on {summary['unanswerable_questions']} out-of-scope queries |",
        f"| **Overall Test Pass Rate** | **{summary['overall_pass_count']}/{summary['total_questions']} ({summary['overall_pass_count'] / summary['total_questions']:.2%})** | End-to-end RAG evaluation suite |",
        "",
        "## Per-Question Breakdown",
        "",
        "| ID | Type | Expected | Actual Sources | P@K | R@K | MRR | Grounded | Status |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    for row in rows:
        lines.append(
            f"| {row['id']} | `{row['type']}` | {row['expected']} | {row['actual_sources']} "
            f"| {row['p_at_k']} | {row['r_at_k']} | {row['mrr']} | {row['grounded']} | **{row['status']}** |"
        )

    lines.append("")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    summary = run_evaluation(delay_seconds=2.5)
    print("\n" + "=" * 80)
    print("EVALUATION SUMMARY")
    print("=" * 80)
    print(f"Total Questions:    {summary['total_questions']}")
    print(f"Precision@{summary['top_k']}:        {summary['precision_at_k']:.2%}")
    print(f"Recall@{summary['top_k']}:           {summary['recall_at_k']:.2%}")
    print(f"MRR:                {summary['mrr']:.4f}")
    print(f"Answer Correctness: {summary['answer_correctness']:.2%}")
    print(f"Citation Accuracy:  {summary['citation_accuracy']:.2%}")
    print(f"Abstention Rate:    {summary['abstention_rate']:.2%}")
    print(
        f"Overall Pass Rate:  {summary['overall_pass_count']}/{summary['total_questions']} "
        f"({summary['overall_pass_count'] / summary['total_questions']:.2%})"
    )
    print(f"Report written to:  {REPORT_PATH}")


if __name__ == "__main__":
    main()
