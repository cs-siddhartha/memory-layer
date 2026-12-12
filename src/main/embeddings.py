"""Generate vectors for memory and query text with the configured provider."""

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
    """Read the provider model and its result without storing request metadata."""

    model: str
    data: list[_EmbeddingResult] = Field(min_length=1, max_length=1)


async def generate_embedding(client: httpx2.AsyncClient, content: str) -> list[float]:
    """Fetch and validate one vector before the caller performs database work."""
    try:
        response = await client.post(
            "https://api.openai.com/v1/embeddings",
            json={
                "input": content,
                "model": EMBEDDING_MODEL,
                "dimensions": EMBEDDING_DIMENSIONS,
                "encoding_format": "float",
            },
        )
        response.raise_for_status()
        result = _EmbeddingResponse.model_validate_json(response.content)
    except (httpx2.HTTPError, ValidationError):
        raise EmbeddingUnavailable from None

    item = result.data[0]
    if (
        result.model != EMBEDDING_MODEL
        or item.index != 0
        or len(item.embedding) != EMBEDDING_DIMENSIONS
        or any(
            not isfinite(value) or abs(value) > 3.4028234663852886e38
            for value in item.embedding
        )
        or not any(abs(value) >= 1.1754943508222875e-38 for value in item.embedding)
    ):
        raise EmbeddingUnavailable
    return item.embedding
