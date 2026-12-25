"""Unit and integration tests for retrieval accuracy, citations, memory, and abstention."""

from __future__ import annotations

from types import SimpleNamespace

from app.services.llm_service import (
    ABSTENTION_MESSAGE,
    ConversationMemory,
    LLMService,
    _GroundedLLMOutput,
    build_citations_from_chunks,
)
from app.services.retriever import RetrieverService, detect_categories


def test_category_detection_single_and_cross_product() -> None:
    assert detect_categories("What is the senior citizen FD rate?") == ["fixed_deposits_wealth"]
    cross = detect_categories("What is the UPI daily limit and personal loan processing fee?")
    assert set(cross) == {"payments_upi", "personal_loans"}
    assert detect_categories("What is the weather in Tokyo?") == []


def test_retrieval_accuracy_across_all_six_pdfs_and_off_topic_rejection() -> None:
    retriever = RetrieverService()
    expected = [
        ("What is the minimum FD deposit and senior citizen rate?", "sample_1.pdf"),
        ("When is a failed UPI payment auto-reversed?", "sample_2.pdf"),
        ("What is the annual fee on the FinBase Luxe credit card?", "sample_3.pdf"),
        ("Is the FinBase savings account zero balance and what are the interest slabs?", "sample_4.pdf"),
        ("What is the foreclosure charge if I close my personal loan in 18 months?", "sample_5.pdf"),
        ("What documents are required for Video KYC verification?", "sample_6.pdf"),
    ]
    for query, expected_doc in expected:
        res = retriever.retrieve(query)
        assert res.is_sufficient is True
        assert any(c["metadata"]["source"] == expected_doc for c in res.chunks), (
            f"Expected {expected_doc} for query {query!r}, got {[c['metadata'] for c in res.chunks]}"
        )

    cross = retriever.retrieve("What is the daily UPI limit and personal loan processing fee?")
    assert {"sample_2.pdf", "sample_5.pdf"}.issubset({c["metadata"]["source"] for c in cross.chunks})

    off_topic = retriever.retrieve("What is the current weather in Tokyo?")
    assert off_topic.is_sufficient is False
    assert off_topic.chunks == []


def test_strict_citations_and_abstention_with_mocked_llm() -> None:
    class _FakeModels:
        def generate_content(self, model: str, contents: str, config: object):
            if "<conversation_history>" in contents:
                return SimpleNamespace(text="What is the senior citizen interest rate for a 1-year FD?")
            if "30-year home loan" in contents:
                return SimpleNamespace(
                    parsed=_GroundedLLMOutput(
                        answer=ABSTENTION_MESSAGE,
                        is_answerable=False,
                        used_chunk_indices=[],
                    )
                )
            return SimpleNamespace(
                parsed=_GroundedLLMOutput(
                    answer="Senior citizens earn 8.00% p.a. on a 1-year FD.",
                    is_answerable=True,
                    used_chunk_indices=[0],
                )
            )

    fake_client = SimpleNamespace(models=_FakeModels())
    service = LLMService(
        retriever=RetrieverService(),
        memory=ConversationMemory(max_turns=4),
        client=fake_client,  # type: ignore[arg-type]
    )

    t1 = service.generate_answer("What is the regular interest rate for a 1-year FD?", "mem_1")
    assert t1.grounded is True
    assert t1.sources and t1.sources[0]["document"] == "sample_1.pdf"

    t2 = service.generate_answer("What about senior citizens?", "mem_1")
    assert t2.standalone_query == "What is the senior citizen interest rate for a 1-year FD?"
    assert t2.grounded is True

    oos = service.generate_answer("Does FinBase offer a 30-year home loan?")
    assert oos.grounded is False
    assert oos.sources == []

    citations = build_citations_from_chunks(
        [{"text": "x", "similarity": 0.8, "metadata": {"source": "sample_5.pdf", "section": "Sec 6.2", "page": 3}}],
        used_indices=[0, 42],
    )
    assert citations == [
        {
            "document": "sample_5.pdf",
            "section": "Sec 6.2",
            "page": 3,
            "category": "",
            "similarity": 0.8,
        }
    ]
