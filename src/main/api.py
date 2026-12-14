"""HTTP resource operations for evidence, ingestion, and memories."""

from collections.abc import AsyncIterator
from typing import Annotated
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    Header,
    Query,
    Request,
    Response,
    status,
)

from main.auth import Caller, authenticate_client
from main.config import Identifier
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
from main.source_events import SourceEventCreate, SourceEventRead

router = APIRouter(
    prefix="/v1",
    dependencies=[Depends(authenticate_client)],
    responses={
        401: {"description": "Missing or invalid bearer token"},
        403: {"description": "Owner or scope not permitted"},
        503: {"description": "A required database or model provider is unavailable"},
    },
)
PageSize = Annotated[int, Query(ge=1, le=100)]
PageOffset = Annotated[int, Query(ge=0, le=10_000)]


async def _request_service(
    request: Request, caller: Caller
) -> AsyncIterator[MemoryService]:
    """Attach the authenticated caller to the shared service for this request."""
    async with open_memory_service(request.app.state, caller) as service:
        yield service


Service = Annotated[MemoryService, Depends(_request_service, scope="function")]


@router.post(
    "/ingestions",
    tags=["Ingestion"],
    responses={
        409: {"description": "Idempotency key already used for different evidence"}
    },
)
async def post_ingestion(
    data: SourceEventCreate,
    service: Service,
    key: Annotated[IngestionKey, Header(alias="Idempotency-Key")],
) -> IngestionResult:
    """Save attributed messages, extract facts, and make them searchable before returning."""
    return await service.ingest(data, key)


@router.post("/source-events", status_code=status.HTTP_201_CREATED, tags=["Sources"])
async def post_source_event(
    data: SourceEventCreate,
    request: Request,
    response: Response,
    service: Service,
) -> SourceEventRead:
    """Commit original input before returning its stable evidence reference."""
    result = await service.record_source(data)
    response.headers["Location"] = str(
        request.url_for("read_source_event", event_id=result.id).include_query_params(
            owner_id=result.owner_id, scope_id=result.scope_id
        )
    )
    return result


@router.get(
    "/source-events/{event_id}",
    tags=["Sources"],
    responses={404: {"description": "Source event not found in this owner and scope"}},
)
async def read_source_event(
    event_id: UUID,
    owner_id: Annotated[Identifier, Query()],
    scope_id: Annotated[Identifier, Query()],
    service: Service,
) -> SourceEventRead:
    """Return the original evidence matching the requested scope and identifier."""
    return await service.get_source(event_id, owner_id, scope_id)


@router.post(
    "/memories",
    status_code=status.HTTP_201_CREATED,
    tags=["Memories"],
    responses={
        404: {"description": "Supporting source not found in this owner and scope"},
        409: {"description": "A database constraint prevents the write"},
    },
)
async def post_memory(
    data: MemoryCreate,
    request: Request,
    response: Response,
    service: Service,
) -> MemoryRead:
    """Commit a supplied fact and its history together, linked to existing evidence."""
    result = await service.add(data)
    response.headers["Location"] = str(
        request.url_for("read_memory", memory_id=result.id).include_query_params(
            owner_id=result.owner_id, scope_id=result.scope_id
        )
    )
    return result


@router.post("/memories/search", tags=["Memories"])
async def post_memory_search(
    data: MemorySearch, service: Service
) -> list[MemorySearchHit]:
    """Embed the query and retrieve matching facts from the authorized scope.

    Combined ranking uses keyword, entity, and applicable temporal signals within
    the semantic candidate window. Temporal intent can be supplied explicitly.
    """
    return await service.search(data)


@router.get(
    "/memories/{memory_id}",
    tags=["Memories"],
    responses={404: {"description": "Memory not found in this owner and scope"}},
)
async def read_memory(
    memory_id: UUID,
    owner_id: Annotated[Identifier, Query()],
    scope_id: Annotated[Identifier, Query()],
    service: Service,
) -> MemoryRead:
    """Return an explicit fact with the source reference needed to inspect evidence."""
    return await service.get(memory_id, owner_id, scope_id)


@router.patch(
    "/memories/{memory_id}",
    tags=["Memories"],
    responses={
        404: {"description": "Memory or supporting source not found in this scope"}
    },
)
async def patch_memory(
    memory_id: UUID,
    data: MemoryCorrection,
    owner_id: Annotated[Identifier, Query()],
    scope_id: Annotated[Identifier, Query()],
    service: Service,
) -> MemoryRead:
    """Correct a memory and append its revision before responding."""
    return await service.correct(memory_id, owner_id, scope_id, data)


@router.get(
    "/memories/{memory_id}/history",
    tags=["Memories"],
    responses={404: {"description": "Memory not found in this owner and scope"}},
)
async def read_memory_history(
    memory_id: UUID,
    owner_id: Annotated[Identifier, Query()],
    scope_id: Annotated[Identifier, Query()],
    service: Service,
    limit: PageSize = 20,
    offset: PageOffset = 0,
) -> list[MemoryRevisionRead]:
    """Return the revision snapshots of an authorized memory."""
    return await service.history(
        memory_id, owner_id, scope_id, limit=limit, offset=offset
    )


@router.delete(
    "/memories/{memory_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Memories"],
    responses={404: {"description": "Memory not found in this owner and scope"}},
)
async def remove_memory(
    memory_id: UUID,
    owner_id: Annotated[Identifier, Query()],
    scope_id: Annotated[Identifier, Query()],
    service: Service,
) -> Response:
    """Remove the memory and its history atomically."""
    await service.delete(memory_id, owner_id, scope_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/source-events", tags=["Sources"])
async def read_source_events(
    owner_id: Annotated[Identifier, Query()],
    scope_id: Annotated[Identifier, Query()],
    service: Service,
    harness_id: Annotated[Identifier | None, Query()] = None,
    session_id: Annotated[Identifier | None, Query()] = None,
    limit: PageSize = 20,
    offset: PageOffset = 0,
) -> list[SourceEventRead]:
    """List recent evidence within an authorized owner and scope."""
    return await service.sources(
        owner_id,
        scope_id,
        harness_id=harness_id,
        session_id=session_id,
        limit=limit,
        offset=offset,
    )


@router.get("/memories", tags=["Memories"])
async def read_memories(
    owner_id: Annotated[Identifier, Query()],
    scope_id: Annotated[Identifier, Query()],
    service: Service,
    memory_type: Annotated[Identifier | None, Query()] = None,
    source_event_id: UUID | None = None,
    limit: PageSize = 20,
    offset: PageOffset = 0,
) -> list[MemoryRead]:
    """List recent memories within an authorized owner and scope."""
    return await service.memories(
        owner_id,
        scope_id,
        memory_type=memory_type,
        source_event_id=source_event_id,
        limit=limit,
        offset=offset,
    )
