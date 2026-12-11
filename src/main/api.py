"""HTTP resource operations for evidence and explicit memories."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from main.database import get_session
from main.memories import (
    MemoryCreate,
    MemoryRead,
    SourceEventNotFound,
    create_memory,
    get_memory,
)
from main.source_events import (
    Identifier,
    SourceEventCreate,
    SourceEventRead,
    create_source_event,
    get_source_event,
)

router = APIRouter(
    prefix="/v1",
    responses={503: {"description": "Database unavailable or not configured"}},
)
Session = Annotated[AsyncSession, Depends(get_session, scope="function")]


@router.post("/source-events", status_code=status.HTTP_201_CREATED, tags=["Sources"])
async def post_source_event(
    data: SourceEventCreate, request: Request, response: Response, session: Session
) -> SourceEventRead:
    """Commit original input before returning its stable evidence reference."""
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
    session: Session,
) -> SourceEventRead:
    """Return the original evidence matching the requested scope and identifier."""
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
    data: MemoryCreate, request: Request, response: Response, session: Session
) -> MemoryRead:
    """Commit a supplied fact and its history together, linked to existing evidence."""
    try:
        async with session.begin():
            memory = await create_memory(session, data)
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


@router.get(
    "/memories/{memory_id}",
    tags=["Memories"],
    responses={404: {"description": "Memory not found in this owner and scope"}},
)
async def read_memory(
    memory_id: UUID,
    owner_id: Annotated[Identifier, Query()],
    scope_id: Annotated[Identifier, Query()],
    session: Session,
) -> MemoryRead:
    """Return an explicit fact with the source reference needed to inspect evidence."""
    memory = await get_memory(session, memory_id, owner_id=owner_id, scope_id=scope_id)
    if memory is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Memory not found"
        )
    return MemoryRead.model_validate(memory)
