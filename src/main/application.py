"""HTTP entry point for the memory service."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx2
from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.exc import TimeoutError as DatabaseTimeoutError
from sqlalchemy.ext.asyncio import async_sessionmaker

from main.api import router
from main.config import Settings
from main.database import create_database_engine
from main.embeddings import EmbeddingUnavailable


def create_app() -> FastAPI:
    """Validate configuration before serving requests and assemble the HTTP app."""
    settings = Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Share a connection pool across requests and dispose it on shutdown."""
        engine = create_database_engine(settings) if settings.database_url else None
        app.state.session_factory = (
            async_sessionmaker(engine, expire_on_commit=False) if engine else None
        )
        key = settings.embedding_api_key
        client = (
            httpx2.AsyncClient(
                headers={"Authorization": f"Bearer {key.get_secret_value()}"},
                timeout=10.0,
            )
            if key is not None
            else None
        )
        app.state.embedding_client = client
        try:
            yield
        finally:
            app.state.session_factory = None
            app.state.embedding_client = None
            try:
                if client is not None:
                    await client.aclose()
            finally:
                if engine is not None:
                    await engine.dispose()

    app = FastAPI(title=settings.app_name, lifespan=lifespan)
    app.state.api_clients = settings.api_clients
    app.include_router(router)

    @app.exception_handler(EmbeddingUnavailable)
    async def embedding_unavailable(_request: Request, _exc: Exception) -> JSONResponse:
        """Return a retriable response without leaking provider details or fact text."""
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "detail": "Embedding provider is unavailable or returned an invalid vector"
            },
        )

    @app.exception_handler(OperationalError)
    @app.exception_handler(DatabaseTimeoutError)
    async def database_unavailable(_request: Request, _exc: Exception) -> JSONResponse:
        """Keep database connection details out of HTTP failure responses."""
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": "Database is unavailable"},
        )

    @app.exception_handler(IntegrityError)
    async def constraint_conflict(_request: Request, _exc: Exception) -> JSONResponse:
        """Report rejected writes without exposing SQL or stored source content."""
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"detail": "A database constraint prevents this write"},
        )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app
