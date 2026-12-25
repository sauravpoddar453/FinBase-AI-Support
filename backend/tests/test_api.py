"""FastAPI endpoint, CORS, startup auto-indexing, and error-handling tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient

from app import main as app_main
from app.routes import chat as chat_route
from app.services.llm_service import ABSTENTION_MESSAGE, ChatAnswer


def test_health_check_and_cors() -> None:
    with TestClient(app_main.create_app()) as client:
        for path in ("/", "/api/health"):
            res = client.get(path, headers={"Origin": "http://localhost:5173"})
            assert res.status_code == 200
            assert res.json() == {"status": "ok", "service": "FinBase RAG Assistant"}
            assert res.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_chat_endpoint_grounded_response(monkeypatch) -> None:
    class _StubLLM:
        def __init__(self) -> None:
            self.memory = SimpleNamespace(clear=lambda _cid: None)

        def generate_answer(self, question: str, conversation_id: str | None = None) -> ChatAnswer:
            return ChatAnswer(
                answer="The foreclosure charge before 24 months is 3% of the outstanding principal plus 18% GST.",
                sources=[
                    {
                        "document": "sample_5.pdf",
                        "section": "Section 6.2: Foreclosure Charges & Rules",
                        "page": 3,
                    }
                ],
                grounded=True,
                top_similarity=0.845,
                conversation_id=conversation_id,
            )

    monkeypatch.setattr(chat_route, "get_llm_service", lambda: _StubLLM())

    with TestClient(app_main.create_app()) as client:
        res = client.post(
            "/api/chat",
            json={"question": "What is the foreclosure charge?", "conversation_id": "s1"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["grounded"] is True
        assert body["confidence"] == 0.845
        assert body["sources"] == [
            {
                "document": "sample_5.pdf",
                "section": "Section 6.2: Foreclosure Charges & Rules",
                "page": 3,
            }
        ]
        assert "3%" in body["answer"]


def test_chat_endpoint_abstention_response(monkeypatch) -> None:
    class _AbstainLLM:
        def generate_answer(self, question: str, conversation_id: str | None = None) -> ChatAnswer:
            return ChatAnswer(
                answer=ABSTENTION_MESSAGE,
                sources=[],
                grounded=False,
                top_similarity=0.21,
                conversation_id=conversation_id,
            )

    monkeypatch.setattr(chat_route, "get_llm_service", lambda: _AbstainLLM())

    with TestClient(app_main.create_app()) as client:
        res = client.post(
            "/api/chat",
            json={"question": "Does FinBase offer a 30-year home loan?", "conversation_id": "s2"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["grounded"] is False
        assert body["sources"] == []
        assert body["confidence"] == 0.21


def test_chat_endpoint_validation_and_error_handling(monkeypatch) -> None:
    with TestClient(app_main.create_app()) as client:
        # Whitespace-only question rejected with 422
        empty_res = client.post("/api/chat", json={"question": "   ", "conversation_id": "s3"})
        assert empty_res.status_code == 422

    class _TimeoutLLM:
        def generate_answer(self, question: str, conversation_id: str | None = None) -> ChatAnswer:
            raise httpx.ReadTimeout("Gemini timeout")

    monkeypatch.setattr(chat_route, "get_llm_service", lambda: _TimeoutLLM())
    with TestClient(app_main.create_app()) as client:
        timeout_res = client.post("/api/chat", json={"question": "What is UPI limit?"})
        assert timeout_res.status_code == 504

    class _DBErrorLLM:
        def generate_answer(self, question: str, conversation_id: str | None = None) -> ChatAnswer:
            raise RuntimeError("ChromaDB connection failure")

    monkeypatch.setattr(chat_route, "get_llm_service", lambda: _DBErrorLLM())
    with TestClient(app_main.create_app()) as client:
        db_res = client.post("/api/chat", json={"question": "What is UPI limit?"})
        assert db_res.status_code == 503


def test_startup_auto_indexing_triggers_when_vector_store_empty(monkeypatch, tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_vs"
    mock_settings = SimpleNamespace(
        vector_db_path=empty_dir,
        chroma_collection_name="empty_test_col",
        data_dir=Path("data"),
        frontend_url="http://localhost:5173",
    )
    ingest_called: list[bool] = []

    monkeypatch.setattr(app_main, "get_settings", lambda: mock_settings)
    monkeypatch.setattr(
        app_main,
        "ingest_pdfs",
        lambda force=False: ingest_called.append(force) or {"sample_1.pdf": 10},
    )

    count = app_main.ensure_vector_store_ready()
    assert ingest_called == [False]
    assert count == 0


def test_transcribe_endpoint(monkeypatch) -> None:
    import base64

    class _StubTranscribeLLM:
        def transcribe_audio(self, audio_bytes: bytes, mime_type: str = "audio/webm") -> str:
            if mime_type == "text/plain":
                raise ValueError("Unsupported audio format: text/plain")
            assert audio_bytes == b"fake-audio"
            return "What is the minimum FD deposit?"

    monkeypatch.setattr(chat_route, "get_llm_service", lambda: _StubTranscribeLLM())
    encoded = base64.b64encode(b"fake-audio").decode("ascii")

    with TestClient(app_main.create_app()) as client:
        ok_res = client.post(
            "/api/transcribe",
            json={"audio_base64": encoded, "mime_type": "audio/webm;codecs=opus"},
        )
        assert ok_res.status_code == 200
        assert ok_res.json() == {"transcript": "What is the minimum FD deposit?"}

        bad_b64_res = client.post(
            "/api/transcribe",
            json={"audio_base64": "not-valid-base64!!!", "mime_type": "audio/webm"},
        )
        assert bad_b64_res.status_code == 400

        bad_mime_res = client.post(
            "/api/transcribe",
            json={"audio_base64": encoded, "mime_type": "text/plain"},
        )
        assert bad_mime_res.status_code == 400
