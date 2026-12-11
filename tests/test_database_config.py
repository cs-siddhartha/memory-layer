"""Check database configuration without opening network connections."""

import asyncio

import pytest
from pydantic import SecretStr, ValidationError
from sqlalchemy.ext.asyncio import AsyncEngine

from main.config import Settings
from main.database import create_database_engine, database_url


def test_database_configuration_is_required_only_for_database_access() -> None:
    settings = Settings(_env_file=None, database_url=None)
    with pytest.raises(ValueError, match="MEMORY_LAYER_DATABASE_URL"):
        database_url(settings)


@pytest.mark.parametrize(
    "url",
    [
        "not-a-url-private-password",
        "sqlite:///private-password.db",
        "postgresql+psycopg://user:private-password@localhost",
        "postgresql+psycopg://user@localhost:private-password/database",
    ],
)
def test_invalid_database_urls_do_not_expose_credentials(url: str) -> None:
    with pytest.raises(ValidationError) as error:
        Settings(_env_file=None, database_url=SecretStr(url))

    assert "postgresql+psycopg" in str(error.value)
    assert "private-password" not in str(error.value)


def test_engine_creation_is_lazy_and_preserves_encoded_credentials() -> None:
    settings = Settings(
        _env_file=None,
        database_url=SecretStr(
            "postgresql+psycopg://user:private%40password@localhost/memory_layer"
        ),
    )
    assert database_url(settings).password == "private@password"
    assert "private" not in repr(settings)
    engine = create_database_engine(settings)
    assert isinstance(engine, AsyncEngine)
    asyncio.run(engine.dispose())
