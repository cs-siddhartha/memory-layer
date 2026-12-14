"""Expose the shared memory service as stateless Streamable HTTP tools."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated
from uuid import UUID

from fastapi import HTTPException
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field
from starlette.datastructures import State
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from main.auth import authenticate_client, bearer
from main.config import ApiClientGrant, Identifier
from main.ingestion import IngestionKey, IngestionResult
from main.memories import (
    MemoryCorrection,
    MemoryCreate,
    MemoryRead,
    MemoryRevisionRead,
    MemorySearch,
    MemorySearchHit,
)
from main.service import MemoryService, open_memory_service
from main.service_errors import DEPENDENCY_ERRORS, ServiceError, dependency_failure
from main.source_events import SourceEventCreate, SourceEventRead

ToolContext = Context[None, Request]
PageSize = Annotated[int, Field(ge=1, le=100)]
PageOffset = Annotated[int, Field(ge=0, le=10_000)]


class AuthenticatedMCP:
    """Authenticate every transport request before the SDK processes its body."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        request = Request(scope, receive)
        try:
            request.state.memory_layer_caller = await authenticate_client(
                request, await bearer(request)
            )
        except HTTPException as exc:
            response = JSONResponse(
                {"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


@asynccontextmanager
async def _tool_service(ctx: ToolContext, state: State) -> AsyncIterator[MemoryService]:
    """Open a session under the authenticated HTTP grant and map expected tool errors."""
    request = ctx.request_context.request
    caller = (
        getattr(request.state, "memory_layer_caller", None)
        if request is not None
        else None
    )
    if not isinstance(caller, ApiClientGrant):
        raise ToolError("401: Missing or invalid bearer token")
    try:
        async with open_memory_service(state, caller) as service:
            yield service
    except ServiceError as exc:
        raise ToolError(f"{exc.status_code}: {exc.detail}") from None
    except DEPENDENCY_ERRORS as exc:
        failure = dependency_failure(exc)
        raise ToolError(f"{failure.status_code}: {failure.detail}") from None


def build_mcp_server(name: str, state: State) -> MCPServer[None]:
    """Bind tool schemas to the same operations used by the REST routes."""
    server: MCPServer[None] = MCPServer(name)
    read_only = ToolAnnotations(read_only_hint=True, open_world_hint=False)
    additive = ToolAnnotations(destructive_hint=False, open_world_hint=False)
    idempotent_add = ToolAnnotations(
        destructive_hint=False, idempotent_hint=True, open_world_hint=True
    )

    @server.tool(annotations=idempotent_add)
    async def ingest_source(
        ctx: ToolContext, source: SourceEventCreate, idempotency_key: IngestionKey
    ) -> IngestionResult:
        """Extract searchable facts from attributed messages. Reuse the key to retry the same source."""
        async with _tool_service(ctx, state) as service:
            return await service.ingest(source, idempotency_key)

    @server.tool(annotations=additive)
    async def record_source(
        ctx: ToolContext, source: SourceEventCreate
    ) -> SourceEventRead:
        """Save original messages as evidence for an explicit memory."""
        async with _tool_service(ctx, state) as service:
            return await service.record_source(source)

    @server.tool(annotations=read_only)
    async def get_source(
        ctx: ToolContext, event_id: UUID, owner_id: Identifier, scope_id: Identifier
    ) -> SourceEventRead:
        """Read the source messages and their writer's harness ID."""
        async with _tool_service(ctx, state) as service:
            return await service.get_source(event_id, owner_id, scope_id)

    @server.tool(
        annotations=ToolAnnotations(destructive_hint=False, open_world_hint=True)
    )
    async def add_memory(ctx: ToolContext, memory: MemoryCreate) -> MemoryRead:
        """Write an explicit fact supported by an existing source event."""
        async with _tool_service(ctx, state) as service:
            return await service.add(memory)

    @server.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=True))
    async def search_memories(
        ctx: ToolContext, search: MemorySearch
    ) -> list[MemorySearchHit]:
        """Search current scoped facts and return each hit's evidence and relevance scores."""
        async with _tool_service(ctx, state) as service:
            return await service.search(search)

    @server.tool(annotations=read_only)
    async def get_memory(
        ctx: ToolContext, memory_id: UUID, owner_id: Identifier, scope_id: Identifier
    ) -> MemoryRead:
        """Read a single current fact within a scope."""
        async with _tool_service(ctx, state) as service:
            return await service.get(memory_id, owner_id, scope_id)

    @server.tool(annotations=read_only)
    async def memory_history(
        ctx: ToolContext,
        memory_id: UUID,
        owner_id: Identifier,
        scope_id: Identifier,
        limit: PageSize = 20,
        offset: PageOffset = 0,
    ) -> list[MemoryRevisionRead]:
        """Read earlier fact revisions and their supporting sources, newest first."""
        async with _tool_service(ctx, state) as service:
            return await service.history(
                memory_id, owner_id, scope_id, limit=limit, offset=offset
            )

    @server.tool(
        annotations=ToolAnnotations(destructive_hint=True, open_world_hint=True)
    )
    async def correct_memory(
        ctx: ToolContext,
        memory_id: UUID,
        owner_id: Identifier,
        scope_id: Identifier,
        correction: MemoryCorrection,
    ) -> MemoryRead:
        """Correct a current fact using new evidence while preserving prior revisions."""
        async with _tool_service(ctx, state) as service:
            return await service.correct(memory_id, owner_id, scope_id, correction)

    @server.tool(
        annotations=ToolAnnotations(destructive_hint=True, open_world_hint=False)
    )
    async def delete_memory(
        ctx: ToolContext, memory_id: UUID, owner_id: Identifier, scope_id: Identifier
    ) -> dict[str, bool]:
        """Permanently delete a memory and its revision history."""
        async with _tool_service(ctx, state) as service:
            await service.delete(memory_id, owner_id, scope_id)
        return {"deleted": True}

    @server.tool(annotations=read_only)
    async def list_memories(
        ctx: ToolContext,
        owner_id: Identifier,
        scope_id: Identifier,
        memory_type: Identifier | None = None,
        source_event_id: UUID | None = None,
        limit: PageSize = 20,
        offset: PageOffset = 0,
    ) -> list[MemoryRead]:
        """List scoped facts with optional type and source filters."""
        async with _tool_service(ctx, state) as service:
            return await service.memories(
                owner_id,
                scope_id,
                memory_type=memory_type,
                source_event_id=source_event_id,
                limit=limit,
                offset=offset,
            )

    @server.tool(annotations=read_only)
    async def list_sources(
        ctx: ToolContext,
        owner_id: Identifier,
        scope_id: Identifier,
        harness_id: Identifier | None = None,
        session_id: Identifier | None = None,
        limit: PageSize = 20,
        offset: PageOffset = 0,
    ) -> list[SourceEventRead]:
        """List scoped sources with optional origin filters."""
        async with _tool_service(ctx, state) as service:
            return await service.sources(
                owner_id,
                scope_id,
                harness_id=harness_id,
                session_id=session_id,
                limit=limit,
                offset=offset,
            )

    return server
