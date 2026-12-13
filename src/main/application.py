"""HTTP entry point for the memory service."""

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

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
from main.extraction import ExtractionUnavailable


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
        async with AsyncExitStack() as resources:
            if engine is not None:
                resources.push_async_callback(engine.dispose)
            app.state.embedding_client = None
            app.state.extraction_client = None
            app.state.extraction_model = settings.extraction_model
            if settings.embedding_api_key is not None:
                app.state.embedding_client = await resources.enter_async_context(
                    httpx2.AsyncClient(
                        headers={
                            "Authorization": (
                                f"Bearer {settings.embedding_api_key.get_secret_value()}"
                            )
                        },
                        timeout=10.0,
                    )
                )
            if settings.extraction_api_key is not None:
                app.state.extraction_client = await resources.enter_async_context(
                    httpx2.AsyncClient(
                        base_url=str(settings.extraction_base_url),
                        headers={
                            "Authorization": (
                                f"Bearer {settings.extraction_api_key.get_secret_value()}"
                            )
                        },
                        timeout=30.0,
                    )
                )
            try:
                yield
            finally:
                app.state.session_factory = None
                app.state.embedding_client = None
                app.state.extraction_client = None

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

    @app.exception_handler(ExtractionUnavailable)
    async def extraction_unavailable(
        _request: Request, _exc: Exception
    ) -> JSONResponse:
        """Keep failed ingestion retryable and provider responses private."""
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "detail": "Extraction provider is unavailable or returned invalid evidence"
            },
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
