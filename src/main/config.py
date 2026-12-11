"""Validated service configuration loaded from the environment."""

from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError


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
