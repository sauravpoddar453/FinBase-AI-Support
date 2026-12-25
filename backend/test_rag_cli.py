"""CLI verification script for Step 2 (Retriever, Grounded LLM, Citations & Memory)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.services.llm_service import LLMService
from app.services.retriever import RetrieverService


def _print_divider(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    settings = get_settings()
    retriever = RetrieverService()

    category_tests = [
        ("fixed_deposits_wealth", "What is the minimum FD deposit and senior citizen interest rate for a 1-year FD?"),
        ("payments_upi", "What happens when a UPI payment fails after money is debited, and what is the compensation if delayed?"),
        ("credit_cards", "What is the annual fee, waiver condition, and foreign currency markup on the FinBase Luxe credit card?"),
        ("savings_banking", "Is the FinBase savings account zero balance and what are the tiered interest rates?"),
        ("personal_loans", "What is the foreclosure charge if I close my personal loan in 18 months?"),
        ("kyc_security", "What documents are required to complete Video KYC verification?"),
    ]

    if not settings.gemini_api_key and not os.getenv("GEMINI_API_KEY"):
        print("WARNING: GEMINI_API_KEY not found in backend/.env or environment.")
        print("Running retrieval-only verification (configure backend/.env with GEMINI_API_KEY for full LLM test).")
        _print_divider("RETRIEVAL-ONLY VERIFICATION")
        for label, question in category_tests + [
            ("out_of_scope", "Does FinBase offer a 30-year home loan?")
        ]:
            res = retriever.retrieve(question)
            print(f"\n[{label}] Q: {question}")
            print(f"  top_similarity={res.top_similarity:.4f} | sufficient={res.is_sufficient} | filter={res.applied_filter}")
            for idx, chunk in enumerate(res.chunks):
                meta = chunk["metadata"]
                print(
                    f"  -> [{idx}] {meta['source']} | p.{meta['page']} | {meta['section']} | sim={chunk['similarity']:.4f}"
                )
        sys.exit(2)

    llm_service = LLMService(retriever=retriever)

    _print_divider("1. SIX-CATEGORY GROUNDED RAG VERIFICATION")
    for label, question in category_tests:
        result = llm_service.generate_answer(question)
        print(f"\n[{label}] Q: {question}")
        print(f"Grounded: {result.grounded} | Top Similarity: {result.top_similarity:.4f}")
        print(f"Answer:   {result.answer}")
        print("Sources:")
        for src in result.sources:
            print(f"  - {src['document']} | {src['section']} | Page {src['page']} (sim={src['similarity']})")

    _print_divider("2. FOLLOW-UP CONVERSATION MEMORY TEST")
    conv_id = "cli_followup_session"
    q1 = "What is the regular interest rate for a 1-year fixed deposit?"
    a1 = llm_service.generate_answer(q1, conversation_id=conv_id)
    print(f"\nTurn 1 Q: {q1}")
    print(f"Turn 1 A: {a1.answer}")
    print(f"Turn 1 Sources: {a1.sources}")

    q2 = "What about senior citizens?"
    a2 = llm_service.generate_answer(q2, conversation_id=conv_id)
    print(f"\nTurn 2 Q: {q2}")
    print(f"Rewritten Standalone Query: {a2.standalone_query}")
    print(f"Turn 2 Grounded: {a2.grounded}")
    print(f"Turn 2 A: {a2.answer}")
    print(f"Turn 2 Sources: {a2.sources}")

    _print_divider("3. OUT-OF-SCOPE ABSTENTION TEST")
    oos_q = "Does FinBase offer a 30-year home loan?"
    oos_a = llm_service.generate_answer(oos_q)
    print(f"\nQ: {oos_q}")
    print(f"Grounded: {oos_a.grounded} | Top Similarity: {oos_a.top_similarity:.4f}")
    print(f"Answer:   {oos_a.answer}")
    print(f"Sources:  {oos_a.sources}")


if __name__ == "__main__":
    main()
