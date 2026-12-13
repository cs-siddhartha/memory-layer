"""Generate vectors for memory and query text with the configured provider."""

from collections.abc import Sequence
from math import isfinite
from typing import Annotated

import httpx2
from pydantic import BaseModel, Field, ValidationError

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536
EMBEDDING_VERSION = 1


class EmbeddingUnavailable(RuntimeError):
    """The provider could not return a usable vector for the supplied text."""


class _EmbeddingResult(BaseModel):
    """Validate the shape returned by the provider for one input."""

    index: int
    embedding: list[Annotated[float, Field(strict=True, allow_inf_nan=False)]]


class _EmbeddingResponse(BaseModel):
    """Read the provider model and indexed results without request metadata."""

    model: str
    data: list[_EmbeddingResult]


async def generate_embedding(client: httpx2.AsyncClient, content: str) -> list[float]:
    """Fetch and validate one vector before the caller performs database work."""
    return (await _request_embeddings(client, content, count=1))[0]


async def generate_embeddings(
    client: httpx2.AsyncClient, contents: Sequence[str]
) -> list[list[float]]:
    """Embed an extraction batch in one round trip and return vectors in input order."""
    if not contents:
        return []
    return await _request_embeddings(client, list(contents), count=len(contents))


async def _request_embeddings(
    client: httpx2.AsyncClient, inputs: str | list[str], *, count: int
) -> list[list[float]]:
    """Reject missing, duplicate, or incompatible vectors before a database write."""
    try:
        response = await client.post(
            "https://api.openai.com/v1/embeddings",
            json={
                "input": inputs,
                "model": EMBEDDING_MODEL,
                "dimensions": EMBEDDING_DIMENSIONS,
                "encoding_format": "float",
            },
        )
        response.raise_for_status()
        result = _EmbeddingResponse.model_validate_json(response.content)
    except (httpx2.HTTPError, ValidationError):
        raise EmbeddingUnavailable from None

    items = sorted(result.data, key=lambda item: item.index)
    if result.model != EMBEDDING_MODEL or len(items) != count:
        raise EmbeddingUnavailable
    for index, item in enumerate(items):
        if (
            item.index != index
            or len(item.embedding) != EMBEDDING_DIMENSIONS
            or any(
                not isfinite(value) or abs(value) > 3.4028234663852886e38
                for value in item.embedding
            )
            or not any(abs(value) >= 1.1754943508222875e-38 for value in item.embedding)
        ):
            raise EmbeddingUnavailable
    return [item.embedding for item in items]
