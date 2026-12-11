"""Validated service configuration loaded from the environment."""

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Load startup settings once per app, keeping invalid values out of requests."""

    model_config = SettingsConfigDict(
        env_prefix="MEMORY_LAYER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="forbid",
        str_strip_whitespace=True,
    )

    app_name: str = Field(default="Memory Layer", min_length=1)
    environment: Literal["development", "test", "production"] = "development"
