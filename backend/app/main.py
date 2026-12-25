"""FastAPI entrypoint with CORS, health check, error handlers, and startup auto-indexing."""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.config import get_settings
from app.routes.chat import router as chat_router
from app.services.vector_store import VectorStoreService
from ingest import ingest_pdfs

logger = logging.getLogger(__name__)


def ensure_vector_store_ready() -> int:
    """Verify the vector store has indexed chunks; load prebuilt index or ingest if empty."""
    import shutil

    settings = get_settings()
    vector_store = VectorStoreService(
        persist_directory=settings.vector_db_path,
        collection_name=settings.chroma_collection_name,
    )
    existing_count = vector_store.count()
    if existing_count == 0:
        prebuilt_path = Path(settings.data_dir) / f"{settings.chroma_collection_name}.json.gz"
        if prebuilt_path.exists():
            logger.info("Loading prebuilt vector index from %s...", prebuilt_path)
            vector_store.persist_directory.mkdir(parents=True, exist_ok=True)
            shutil.copy2(prebuilt_path, vector_store.index_path)
            vector_store = VectorStoreService(
                persist_directory=settings.vector_db_path,
                collection_name=settings.chroma_collection_name,
            )
            existing_count = vector_store.count()
            logger.info("Prebuilt vector index loaded. Indexed chunks: %d", existing_count)
            return existing_count

        logger.info(
            "Vector store at %s is empty or missing. Running startup ingestion from %s...",
            settings.vector_db_path,
            settings.data_dir,
        )
        ingest_pdfs(force=False)
        existing_count = vector_store.count()
        logger.info("Startup ingestion complete. Indexed chunks: %d", existing_count)
    else:
        logger.info(
            "Vector store ready at %s (%d indexed chunks).",
            settings.vector_db_path,
            existing_count,
        )
    return existing_count


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize required resources on application startup."""
    try:
        ensure_vector_store_ready()
    except Exception as exc:
        logger.exception("Startup vector store initialization failed: %s", exc)
    yield


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    settings = get_settings()

    application = FastAPI(
        title="FinBase Customer Support Assistant",
        description="Grounded RAG API for FinBase financial knowledge base queries.",
        version="1.0.0",
        lifespan=lifespan,
    )

    allowed_origins = list(
        dict.fromkeys(
            origin
            for origin in (
                settings.frontend_url.rstrip("/"),
                "http://localhost:5173",
                "http://127.0.0.1:5173",
            )
            if origin
        )
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        errors = [err.get("msg", "Invalid request payload.") for err in exc.errors()]
        return JSONResponse(
            status_code=422,
            content={
                "detail": errors[0] if errors else "Invalid request payload.",
                "errors": errors,
            },
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server exception: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An unexpected internal server error occurred."},
        )

    @application.get("/", tags=["health"])
    @application.get("/api/health", tags=["health"])
    def health_check() -> dict[str, str]:
        return {"status": "ok", "service": "FinBase RAG Assistant"}

    @application.get("/api/status", tags=["health"])
    def service_status() -> dict[str, object]:
        store = VectorStoreService()
        return {
            "status": "ok",
            "service": "FinBase RAG Assistant",
            "gemini_configured": bool(settings.gemini_api_key.strip()),
            "model": settings.gemini_model,
            "embedding_model": settings.embedding_model,
            "indexed_chunks": store.count(),
        }

    application.include_router(chat_router)
    return application


app = create_app()
