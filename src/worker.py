"""Serve the shared REST and MCP application inside a Python Worker."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlsplit

from sqlalchemy import URL
from workers import Request, Response, WorkerEntrypoint, asgi

if TYPE_CHECKING:
    from pyodide.ffi import JsProxy

    from main.config import Settings


def worker_settings(environment: Any) -> Settings:
    """Read only the app bindings and validate grants before serving requests."""
    from main.config import Settings

    values: dict[str, object] = {}
    for name in (
        "embedding_api_key",
        "extraction_api_key",
        "extraction_base_url",
        "extraction_model",
        "api_clients",
        "mcp_allowed_hosts",
        "mcp_allowed_origins",
    ):
        value = getattr(environment, f"MEMORY_LAYER_{name.upper()}", None)
        if value is not None:
            if name in {"api_clients", "mcp_allowed_hosts", "mcp_allowed_origins"}:
                value = json.loads(value)
            values[name] = value
    return Settings.model_validate(values)


class Default(WorkerEntrypoint):
    """Adapt request-scoped Worker bindings and the Hyperdrive database to ASGI."""

    async def fetch(self, request: Request) -> Response | JsProxy:
        # MCP initializes an ephemeral key, so import the app inside the request.
        from main.application import create_app
        from main.worker_database import worker_sessions

        try:
            settings = worker_settings(self.env)
            database = self.env.HYPERDRIVE
            url = URL.create(
                "postgresql+pg8000",
                username=database.user,
                password=database.password,
                host=database.host,
                port=int(database.port),
                database=database.database,
            )
        except (AttributeError, TypeError, ValueError):
            return Response(
                json.dumps({"detail": "Worker configuration is invalid"}),
                status=503,
                headers={"Content-Type": "application/json"},
            )
        is_mcp = urlsplit(request.url).path in {"/mcp", "/mcp/"}
        app = create_app(settings, sessions=worker_sessions(url), enable_mcp=is_mcp)
        return cast("JsProxy", await asgi.fetch(app, request, self.env, self.ctx))
