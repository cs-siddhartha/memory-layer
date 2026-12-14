"""Authenticate harnesses and enforce their configured owner and scope grants."""

from secrets import compare_digest
from typing import Annotated, cast

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from main.config import ApiClientGrant
from main.service_errors import ServiceError

bearer = HTTPBearer(auto_error=False)


async def authenticate_client(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> ApiClientGrant:
    """Resolve the caller from a configured token before opening a database session."""
    if credentials is not None:
        grants = cast(tuple[ApiClientGrant, ...], request.app.state.api_clients)
        supplied = credentials.credentials.encode("utf-8")
        for grant in grants:
            if compare_digest(supplied, grant.token.get_secret_value().encode("ascii")):
                return grant
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing or invalid bearer token",
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_scope(client: ApiClientGrant, owner_id: str, scope_id: str) -> None:
    """Treat request identifiers as filters within the authenticated grant."""
    if owner_id != client.owner_id or scope_id not in client.scope_ids:
        raise ServiceError(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access to this owner and scope is denied",
        )


Caller = Annotated[ApiClientGrant, Depends(authenticate_client)]
