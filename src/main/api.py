"""HTTP resource operations for evidence, ingestion, and memories."""

from typing import Annotated, cast
from uuid import UUID

import httpx2
from fastapi import (
    APIRouter,
    Depends,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    status,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from main.auth import Caller, authenticate_client, require_scope
from main.config import Identifier
from main.database import get_session
from main.embeddings import generate_embedding
from main.ingestion import (
    IdempotencyConflict,
    IngestionKey,
    IngestionResult,
    ingest_source,
)
from main.memories import (
    MemoryCorrection,
    MemoryCreate,
    MemoryRead,
    MemoryRevisionRead,
    MemorySearch,
    MemorySearchHit,
    SourceEventNotFound,
    correct_memory,
    create_memory,
    delete_memory,
    get_memory,
    list_memories,
    list_memory_revisions,
    search_memories,
)
from main.models import Memory
from main.source_events import (
    SourceEventCreate,
    SourceEventRead,
    create_source_event,
    get_source_event,
    list_source_events,
)

router = APIRouter(
    prefix="/v1",
    dependencies=[Depends(authenticate_client)],
    responses={
        401: {"description": "Missing or invalid bearer token"},
        403: {"description": "Owner or scope not permitted"},
        503: {"description": "A required database or model provider is unavailable"},
    },
)
Session = Annotated[AsyncSession, Depends(get_session, scope="function")]
PageSize = Annotated[int, Query(ge=1, le=100)]
PageOffset = Annotated[int, Query(ge=0, le=10_000)]


async def _embed_text(request: Request, content: str) -> list[float] | None:
    """Generate a vector only when embedding generation is configured."""
    client = cast(httpx2.AsyncClient | None, request.app.state.embedding_client)
    return await generate_embedding(client, content) if client is not None else None


@router.post(
    "/ingestions",
    tags=["Ingestion"],
    responses={
        409: {"description": "Idempotency key already used for different evidence"}
    },
)
async def post_ingestion(
    data: SourceEventCreate,
    request: Request,
    caller: Caller,
    session: Session,
    key: Annotated[IngestionKey, Header(alias="Idempotency-Key")],
) -> IngestionResult:
    """Save attributed messages, extract facts, and make them searchable before returning."""
    require_scope(caller, data.owner_id, data.scope_id)
    try:
        return await ingest_source(
            session,
            cast(async_sessionmaker[AsyncSession], request.app.state.session_factory),
            data,
            key,
            extraction_client=cast(
                httpx2.AsyncClient | None, request.app.state.extraction_client
            ),
            embedding_client=cast(
                httpx2.AsyncClient | None, request.app.state.embedding_client
            ),
            model=cast(str, request.app.state.extraction_model),
        )
    except IdempotencyConflict as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from None


@router.post("/source-events", status_code=status.HTTP_201_CREATED, tags=["Sources"])
async def post_source_event(
    data: SourceEventCreate,
    request: Request,
    response: Response,
    caller: Caller,
    session: Session,
) -> SourceEventRead:
    """Commit original input before returning its stable evidence reference."""
    require_scope(caller, data.owner_id, data.scope_id)
    async with session.begin():
        event = await create_source_event(session, data)
        result = SourceEventRead.model_validate(event)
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
    caller: Caller,
    session: Session,
) -> SourceEventRead:
    """Return the original evidence matching the requested scope and identifier."""
    require_scope(caller, owner_id, scope_id)
    event = await get_source_event(
        session, event_id, owner_id=owner_id, scope_id=scope_id
    )
    if event is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Source event not found"
        )
    return SourceEventRead.model_validate(event)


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
    caller: Caller,
    session: Session,
) -> MemoryRead:
    """Commit a supplied fact and its history together, linked to existing evidence."""
    require_scope(caller, data.owner_id, data.scope_id)
    embedding = await _embed_text(request, data.content)
    try:
        async with session.begin():
            memory = await create_memory(session, data, embedding=embedding)
            result = MemoryRead.model_validate(memory)
    except SourceEventNotFound:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Source event not found in this owner and scope",
        ) from None
    response.headers["Location"] = str(
        request.url_for("read_memory", memory_id=result.id).include_query_params(
            owner_id=result.owner_id, scope_id=result.scope_id
        )
    )
    return result


@router.post("/memories/search", tags=["Memories"])
async def post_memory_search(
    data: MemorySearch, request: Request, caller: Caller, session: Session
) -> list[MemorySearchHit]:
    """Embed the query and retrieve matching facts from the authorized scope.

    Combined ranking uses keyword, entity, and applicable temporal signals within
    the semantic candidate window. Temporal intent can be supplied explicitly.
    """
    require_scope(caller, data.owner_id, data.scope_id)
    embedding = await _embed_text(request, data.query)
    if embedding is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Embedding provider is not configured",
        )
    return await search_memories(session, data, embedding)


@router.get(
    "/memories/{memory_id}",
    tags=["Memories"],
    responses={404: {"description": "Memory not found in this owner and scope"}},
)
async def read_memory(
    memory_id: UUID,
    owner_id: Annotated[Identifier, Query()],
    scope_id: Annotated[Identifier, Query()],
    caller: Caller,
    session: Session,
) -> MemoryRead:
    """Return an explicit fact with the source reference needed to inspect evidence."""
    require_scope(caller, owner_id, scope_id)
    memory = await _require_memory(session, memory_id, owner_id, scope_id)
    return MemoryRead.model_validate(memory)


async def _require_memory(
    session: AsyncSession,
    memory_id: UUID,
    owner_id: str,
    scope_id: str,
    *,
    for_update: bool = False,
) -> Memory:
    """Use the same scoped lookup and missing-record response across memory routes."""
    memory = await get_memory(
        session, memory_id, owner_id=owner_id, scope_id=scope_id, for_update=for_update
    )
    if memory is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Memory not found"
        )
    return memory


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
    request: Request,
    owner_id: Annotated[Identifier, Query()],
    scope_id: Annotated[Identifier, Query()],
    caller: Caller,
    session: Session,
) -> MemoryRead:
    """Correct a memory and append its revision before responding."""
    require_scope(caller, owner_id, scope_id)
    embedding = await _embed_text(request, data.content)
    try:
        async with session.begin():
            memory = await _require_memory(
                session, memory_id, owner_id, scope_id, for_update=True
            )
            result = MemoryRead.model_validate(
                await correct_memory(session, memory, data, embedding=embedding)
            )
    except SourceEventNotFound:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Source event not found in this owner and scope",
        ) from None
    return result


@router.get(
    "/memories/{memory_id}/history",
    tags=["Memories"],
    responses={404: {"description": "Memory not found in this owner and scope"}},
)
async def read_memory_history(
    memory_id: UUID,
    owner_id: Annotated[Identifier, Query()],
    scope_id: Annotated[Identifier, Query()],
    caller: Caller,
    session: Session,
    limit: PageSize = 20,
    offset: PageOffset = 0,
) -> list[MemoryRevisionRead]:
    """Return the revision snapshots of an authorized memory."""
    require_scope(caller, owner_id, scope_id)
    memory = await _require_memory(session, memory_id, owner_id, scope_id)
    revisions = await list_memory_revisions(session, memory, limit=limit, offset=offset)
    return [MemoryRevisionRead.model_validate(revision) for revision in revisions]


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
    caller: Caller,
    session: Session,
) -> Response:
    """Remove the memory and its history atomically."""
    require_scope(caller, owner_id, scope_id)
    async with session.begin():
        memory = await _require_memory(
            session, memory_id, owner_id, scope_id, for_update=True
        )
        await delete_memory(session, memory)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/source-events", tags=["Sources"])
async def read_source_events(
    owner_id: Annotated[Identifier, Query()],
    scope_id: Annotated[Identifier, Query()],
    caller: Caller,
    session: Session,
    harness_id: Annotated[Identifier | None, Query()] = None,
    session_id: Annotated[Identifier | None, Query()] = None,
    limit: PageSize = 20,
    offset: PageOffset = 0,
) -> list[SourceEventRead]:
    """List recent evidence within an authorized owner and scope."""
    require_scope(caller, owner_id, scope_id)
    events = await list_source_events(
        session,
        owner_id=owner_id,
        scope_id=scope_id,
        harness_id=harness_id,
        session_id=session_id,
        limit=limit,
        offset=offset,
    )
    return [SourceEventRead.model_validate(event) for event in events]


@router.get("/memories", tags=["Memories"])
async def read_memories(
    owner_id: Annotated[Identifier, Query()],
    scope_id: Annotated[Identifier, Query()],
    caller: Caller,
    session: Session,
    memory_type: Annotated[Identifier | None, Query()] = None,
    source_event_id: UUID | None = None,
    limit: PageSize = 20,
    offset: PageOffset = 0,
) -> list[MemoryRead]:
    """List recent memories within an authorized owner and scope."""
    require_scope(caller, owner_id, scope_id)
    memories = await list_memories(
        session,
        owner_id=owner_id,
        scope_id=scope_id,
        memory_type=memory_type,
        source_event_id=source_event_id,
        limit=limit,
        offset=offset,
    )
    return [MemoryRead.model_validate(memory) for memory in memories]
