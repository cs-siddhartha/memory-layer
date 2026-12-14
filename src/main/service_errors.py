"""Translate expected service failures into public messages shared by the adapters."""

from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.exc import TimeoutError as DatabaseTimeoutError

from main.embeddings import EmbeddingUnavailable
from main.extraction import ExtractionUnavailable


class ServiceError(Exception):
    """A request failure with a stable status and safe public detail."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


DEPENDENCY_ERRORS = (
    EmbeddingUnavailable,
    ExtractionUnavailable,
    OperationalError,
    DatabaseTimeoutError,
    IntegrityError,
)


def dependency_failure(error: Exception) -> ServiceError:
    """Translate provider and database failures without exposing private inputs."""
    if isinstance(error, EmbeddingUnavailable):
        return ServiceError(
            503, "Embedding provider is unavailable or returned an invalid vector"
        )
    if isinstance(error, ExtractionUnavailable):
        return ServiceError(
            503, "Extraction provider is unavailable or returned invalid evidence"
        )
    if isinstance(error, IntegrityError):
        return ServiceError(409, "A database constraint prevents this write")
    return ServiceError(503, "Database is unavailable")
