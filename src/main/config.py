"""Validated service configuration loaded from the environment."""

from typing import Annotated, Literal

from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StringConstraints,
    field_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

Identifier = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, pattern=r"^[^\x00]+$"),
]


class ApiClientGrant(BaseModel):
    """Bind a harness credential to an owner and explicitly permitted scopes."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    token: SecretStr = Field(min_length=32)
    owner_id: Identifier
    scope_ids: frozenset[Identifier] = Field(min_length=1)


class Settings(BaseSettings):
    """Load startup settings once per app, keeping invalid values out of requests."""

    model_config = SettingsConfigDict(
        env_prefix="MEMORY_LAYER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="forbid",
        str_strip_whitespace=True,
        hide_input_in_errors=True,
    )

    app_name: str = Field(default="Memory Layer", min_length=1)
    environment: Literal["development", "test", "production"] = "development"
    database_url: SecretStr | None = None
    embedding_api_key: SecretStr | None = Field(default=None, min_length=1)
    extraction_api_key: SecretStr | None = Field(default=None, min_length=1)
    extraction_base_url: AnyHttpUrl = AnyHttpUrl("https://api.openai.com/v1/")
    extraction_model: Identifier = "gpt-4.1-mini"
    api_clients: tuple[ApiClientGrant, ...] = ()
    mcp_allowed_hosts: tuple[Identifier, ...] = (
        "127.0.0.1",
        "127.0.0.1:*",
        "localhost",
        "localhost:*",
        "[::1]",
        "[::1]:*",
    )
    mcp_allowed_origins: tuple[Identifier, ...] = ()

    @field_validator("api_clients")
    @classmethod
    def validate_api_clients(
        cls, clients: tuple[ApiClientGrant, ...]
    ) -> tuple[ApiClientGrant, ...]:
        """Reject ambiguous credentials and tokens that cannot be used in a header."""
        tokens = [client.token.get_secret_value() for client in clients]
        if any(
            not token.isascii() or not token.isprintable() or " " in token
            for token in tokens
        ):
            raise ValueError(
                "API tokens must use visible ASCII characters without spaces"
            )
        if len(set(tokens)) != len(tokens):
            raise ValueError("API tokens must be unique")
        return clients

    @field_validator("database_url")
    @classmethod
    def validate_database_url(cls, value: SecretStr | None) -> SecretStr | None:
        """Reject unsupported database URLs without printing connection credentials."""
        if value is None:
            return None
        try:
            url = make_url(value.get_secret_value())
        except (ArgumentError, ValueError):
            raise ValueError("Use a postgresql+psycopg:// database URL") from None
        if url.drivername != "postgresql+psycopg" or not url.database:
            raise ValueError("Use a postgresql+psycopg:// URL with a database name")
        return value
