"""Serve the REST and MCP adapters from one application."""

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

import httpx2
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from mcp.server.transport_security import TransportSecuritySettings
from starlette.routing import Route

from main.api import router
from main.config import Settings
from main.database import SessionFactory, open_database
from main.mcp_adapter import AuthenticatedMCP, build_mcp_server
from main.service_errors import DEPENDENCY_ERRORS, ServiceError, dependency_failure


def create_app(
    settings: Settings | None = None,
    *,
    sessions: SessionFactory | None = None,
    enable_mcp: bool = True,
) -> FastAPI:
    """Validate configuration before serving requests and assemble the HTTP app."""
    settings = settings if settings is not None else Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Share a connection pool across requests and dispose it on shutdown."""
        async with AsyncExitStack() as resources:
            app.state.session_factory = (
                await resources.enter_async_context(open_database(settings))
                if sessions is None and settings.database_url
                else sessions
            )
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
            if mcp is not None:
                await resources.enter_async_context(mcp.session_manager.run())
            try:
                yield
            finally:
                app.state.session_factory = None
                app.state.embedding_client = None
                app.state.extraction_client = None

    app = FastAPI(title=settings.app_name, lifespan=lifespan)
    app.state.api_clients = settings.api_clients
    app.include_router(router)
    mcp = build_mcp_server(settings.app_name, app.state) if enable_mcp else None
    if mcp is not None:
        mcp_app = mcp.streamable_http_app(
            stateless_http=True,
            json_response=True,
            transport_security=TransportSecuritySettings(
                allowed_hosts=list(settings.mcp_allowed_hosts),
                allowed_origins=list(settings.mcp_allowed_origins),
            ),
        )
        app.router.routes.append(
            Route("/mcp", AuthenticatedMCP(mcp_app), methods=["GET", "POST", "DELETE"])
        )

    @app.exception_handler(ServiceError)
    async def service_error(_request: Request, exc: ServiceError) -> JSONResponse:
        """Expose a safe application failure in the existing REST error shape."""
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    async def dependency_error(request: Request, exc: Exception) -> JSONResponse:
        """Use the same provider and database error mapping as MCP."""
        return await service_error(request, dependency_failure(exc))

    for error in DEPENDENCY_ERRORS:
        app.add_exception_handler(error, dependency_error)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app
